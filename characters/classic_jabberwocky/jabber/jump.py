"""Identify a joint-drive push-off and tuck schedule using independent PhysX trials."""

import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation


class JumpDrive:
    def __init__(self, device):
        ref = np.load("source/jump_attack_qpos.npy")[:, 7:]
        names = json.loads(Path("character.json").read_text())["dof_names"]
        legs = np.array(
            [n.startswith(("thigh_", "shin_", "hock_", "foot_")) for n in names]
        )
        self.extend = torch.as_tensor(
            (ref[36] - ref[27]) * legs, dtype=torch.float32, device=device
        )
        self.tuck = torch.as_tensor(
            (ref[51] - ref[36]) * legs, dtype=torch.float32, device=device
        )
        self.ankles = torch.tensor(
            [n.startswith(("foot_", "hock_")) for n in names], device=device
        )
        self.thighs = torch.tensor(
            [n.startswith("thigh_") for n in names], device=device
        )

    def offset(self, t, p):
        # Smooth windows on the reference clock control only the leg drives.
        def pulse(start, end, edge):
            return ((t - start) / edge).clamp(0, 1) * ((end - t) / edge).clamp(0, 1)

        push = pulse(p[:, 0], p[:, 0] + p[:, 1], 0.055) * p[:, 2]
        tuck = pulse(p[:, 0] + p[:, 1], p[:, 4], 0.12) * p[:, 3]
        prep = pulse(0.35, p[:, 0] + 0.04, 0.18) * p[:, 5]
        scale = 1 + self.ankles * p[:, 6, None] + self.thighs * p[:, 7, None]
        return (
            self.extend * (push - prep)[:, None] * scale + self.tuck * tuck[:, None]
        ).clamp(-3, 3)


def sole_corners(env):
    m = mujoco.MjModel.from_xml_path("assets/jabber.xml")
    body_names = env.robot_config.kinematic_info.body_names
    ids, points = [], []
    for side in ("L", "R"):
        for part in ("toe", "foot"):
            name = part + "_" + side
            g = m.geom(name + "_collision").id
            box = np.array(list(itertools.product((-1, 1), repeat=3))) * m.geom_size[g]
            points.extend(
                Rotation.from_quat(m.geom_quat[g], scalar_first=True).apply(box)
                + m.geom_pos[g]
            )
            ids.extend([body_names.index(name)] * 8)
    return ids, torch.tensor(np.array(points), device=env.device, dtype=torch.float32)


def clearance(state, ids, points):
    q = state.rigid_body_rot[:, ids]
    v = points.expand(q.shape[0], -1, -1)
    uv = 2 * torch.cross(q[:, :, :3], v, dim=-1)
    rotated = v + q[:, :, 3:] * uv + torch.cross(q[:, :, :3], uv, dim=-1)
    return (state.rigid_body_pos[:, ids, 2] + rotated[:, :, 2]).min(dim=1).values


@torch.no_grad()
def tune(evaluator, folder):
    env = evaluator.env
    rng = np.random.default_rng(1025)
    bounds = np.array(
        [
            [0.77, 1.09],
            [0.12, 0.37],
            [0.0, 4.5],
            [0.0, 2.8],
            [1.65, 2.19],
            [0.0, 1.1],
            [-0.75, 1.8],
            [-0.75, 1.8],
        ]
    )
    mean = np.array([0.95, 0.24, 1.4, 0.9, 1.91, 0.25, 0.1, 0.1])
    std = (bounds[:, 1] - bounds[:, 0]) / 3.6
    ids, points = sole_corners(env)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "jump_drive.json"
    if out.is_file():
        mean = np.array(json.loads(out.read_text())["parameters"])
    best = None
    for iteration in range(8):
        sample = np.clip(rng.normal(mean, std, (env.num_envs, len(mean))), *bounds.T)
        sample[0] = mean
        if best is not None:
            sample[1] = best[1]
        env._jump_params = torch.tensor(sample, device=env.device, dtype=torch.float32)
        env.motion_manager.motion_ids.fill_(3)
        env.motion_manager.motion_times.zero_()
        obs, _ = env.reset(disable_motion_resample=True, sample_flat=True)
        max_clear = torch.zeros(env.num_envs, device=env.device)
        error = torch.zeros_like(max_clear)
        for step in range(114):
            td = evaluator.agent.obs_dict_to_tensordict(
                evaluator.agent.add_agent_info_to_obs(obs)
            )
            obs, *_ = env.step(evaluator._policy_action(td))
            state = env.simulator.get_robot_state()
            if 33 <= step <= 66:
                max_clear = torch.maximum(max_clear, clearance(state, ids, points))
            if step >= 84:
                diff = state.rigid_body_pos - env.context.mimic.ref_state.rigid_body_pos
                error += diff.norm(dim=-1).mean(dim=1) / 30
        score = (
            (max_clear - (max_clear - 1.80).clamp_min(0) * 1.5 - 1.4 * error)
            .cpu()
            .numpy()
        )
        elite = np.argsort(score)[-max(4, env.num_envs // 12) :]
        winner = elite[-1]
        if best is None or score[winner] > best[0]:
            best = (float(score[winner]), sample[winner].copy())
            out.write_text(
                json.dumps(
                    dict(
                        parameters=best[1].tolist(),
                        search_clearance_m=float(max_clear[winner]),
                        landing_error_m=float(error[winner]),
                        iteration=iteration,
                    ),
                    indent=2,
                )
            )
        mean = sample[elite].mean(axis=0)
        std = np.maximum(
            sample[elite].std(axis=0), (bounds[:, 1] - bounds[:, 0]) * 0.033
        )
        print(
            "push-off refinement",
            iteration,
            out.read_text().replace("\n", " "),
            flush=True,
        )
