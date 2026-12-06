"""Use grounded trials to fit phase-dependent foot placement feedback about the PPO walk."""

import json
import mujoco
import numpy as np
import torch


class FootPlacement:
    def __init__(self, device):
        model = mujoco.MjModel.from_xml_path("assets/jabber.xml")
        data = mujoco.MjData(model)
        qs = np.load("source/walk_qpos.npy")[:42]
        self.body_ids = [model.body("foot_" + s).id - 1 for s in ("L", "R")]
        maps = []
        for q in qs:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            phase_map = []
            for s in ("L", "R"):
                joint_ids = [
                    model.joint(f"{p}_{s}_{a}").id
                    for p in ("thigh", "shin", "hock", "foot")
                    for a in "xyz"
                ]
                columns = model.jnt_dofadr[joint_ids]
                jp = np.zeros((3, model.nv))
                jr = np.zeros_like(jp)
                mujoco.mj_jacBody(model, data, jp, jr, model.body("foot_" + s).id)
                jac = np.vstack((jp[:, columns], 0.5 * jr[:, columns]))
                result = np.zeros((model.nv - 6, 2))
                result[columns - 6] = jac.T @ np.linalg.solve(
                    jac @ jac.T + 0.006 * np.eye(6), np.eye(6)[:, :2]
                )
                phase_map.append(result)
            maps.append(phase_map)
        self.maps = torch.tensor(np.asarray(maps), device=device, dtype=torch.float32)

    def offset(self, ctx, t, p):
        actual, ref = ctx.current, ctx.mimic.ref_state
        delta = actual.rigid_body_pos[:, 0] - ref.rigid_body_pos[:, 0]
        velocity = actual.rigid_body_vel[:, 0] - ref.rigid_body_vel[:, 0]
        q = actual.rigid_body_rot[:, 0]
        tilt = torch.stack(
            (
                2 * (q[:, 0] * q[:, 2] + q[:, 3] * q[:, 1]),
                2 * (q[:, 1] * q[:, 2] - q[:, 3] * q[:, 0]),
            ),
            dim=-1,
        )
        command = (
            p[:, :2] * delta[:, :2] + p[:, 2:4] * velocity[:, :2] + p[:, 4:6] * tilt
        )
        command[:, 1] += p[:, 7]
        idx = (t * 30).round().long() % 42
        shift = torch.cos(2 * torch.pi * (idx / 42 - 0.27))
        command[:, 0] += shift * p[:, 8]
        stance = ref.rigid_body_contacts[:, self.body_ids].float()
        xy = (
            command.clamp(-0.38, 0.38)[:, None, :]
            * (stance + (1 - stance) * p[:, 6, None])[:, :, None]
        )
        return (self.maps[idx] * xy[:, :, None, :]).sum((1, 3)).clamp(-0.8, 0.8)


@torch.no_grad()
def tune(evaluator, folder):
    env = evaluator.env
    rng = np.random.default_rng(931)
    bounds = np.array(
        [
            [-1.8, 2.5],
            [-1.8, 2.5],
            [-0.8, 1.2],
            [-0.8, 1.2],
            [-0.8, 1.5],
            [-0.8, 1.5],
            [-1.4, 2.2],
            [-0.17, 0.17],
            [-0.22, 0.22],
        ]
    )
    mean = np.array([0.4, 0.4, 0.2, 0.2, 0.25, 0.25, 0.65, 0.0, 0.0])
    std = (bounds[:, 1] - bounds[:, 0]) / 3.7
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "foot_placement.json"
    if out.exists():
        mean = np.array(json.loads(out.read_text())["parameters"])
    best = None
    for it in range(8):
        pop = np.clip(rng.normal(mean, std, (env.num_envs, len(mean))), *bounds.T)
        pop[0] = 0
        if best is not None:
            pop[1] = best[1]
        env._walk_params = torch.tensor(pop, device=env.device, dtype=torch.float32)
        env.motion_manager.motion_ids.fill_(0)
        env.motion_manager.motion_times.fill_(0.0 if it < 5 else 0.3 * (it - 5))
        obs, _ = env.reset(disable_motion_resample=True, sample_flat=True)
        all_error = torch.zeros(env.num_envs, device=env.device)
        first_done = torch.full_like(all_error, 1.0)
        steps = 210 if it < 3 else 350
        for step in range(steps):
            td = evaluator.agent.obs_dict_to_tensordict(
                evaluator.agent.add_agent_info_to_obs(obs)
            )
            obs, _, done, _, _ = env.step(evaluator._policy_action(td))
            err = (
                (
                    env.context.current.rigid_body_pos
                    - env.context.mimic.ref_state.rigid_body_pos
                )
                .norm(dim=-1)
                .mean(dim=1)
            )
            all_error += err.clamp(max=2.0) / steps
            first_done = torch.minimum(
                first_done, torch.where(done.bool(), step / steps, 1.0)
            )
        score = (first_done * 0.8 - all_error).cpu().numpy()
        elite = np.argsort(score)[-max(5, env.num_envs // 12) :]
        winner = elite[-1]
        best = (score[winner], pop[winner].copy())
        rec = dict(
            parameters=best[1].tolist(),
            mean_error_m=float(all_error[winner]),
            first_done_fraction=float(first_done[winner]),
            untuned_error_m=float(all_error[0]),
            iteration=it,
        )
        out.write_text(json.dumps(rec, indent=2))
        print("walking refinement", it, rec, flush=True)
        mean = pop[elite].mean(axis=0)
        std = np.maximum(pop[elite].std(axis=0), (bounds[:, 1] - bounds[:, 0]) * 0.036)
