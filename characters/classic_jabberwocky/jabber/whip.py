"""Compensate the measured phase lag along six inertial tail segments."""

import json
import numpy as np
import torch


class WhipDrive:
    def __init__(self, device):
        names = json.load(open("character.json"))["dof_names"]
        self.joints = [i for i, n in enumerate(names) if n.startswith("tail")]
        q = np.load("source/tail_whip_qpos.npy")[:, 7:][:, self.joints]
        self.angles = torch.tensor(q, device=device, dtype=torch.float32)
        self.chain = torch.linspace(0, 1, 6, device=device).repeat_interleave(3)
        self.col = torch.arange(len(self.joints), device=device)

    def sample(self, frames):
        f = frames.clamp(0, len(self.angles) - 1)
        lo = f.long()
        hi = (lo + 1).clamp_max(len(self.angles) - 1)
        return torch.lerp(self.angles[lo, self.col], self.angles[hi, self.col], f - lo)

    def apply(self, feed, t, p, active):
        f = t[:, None] * 30 + 1
        lead = p[:, 0, None] + p[:, 1, None] * self.chain
        target = self.sample(f + lead)
        velocity = (self.sample(f + lead + 1) - self.sample(f + lead - 1)) * 0.5
        scale = 1 + p[:, 2, None] + self.chain * p[:, 3, None]
        offset = target * scale - self.sample(f) + velocity * p[:, 4, None]
        feed[:, self.joints] += active[:, None] * offset.clamp(-1.5, 1.5)
        return feed


@torch.no_grad()
def tune(evaluator, folder):
    env = evaluator.env
    rng = np.random.default_rng(1911)
    bounds = np.array(
        [[-1.0, 9.0], [-5.0, 8.0], [-0.4, 1.5], [-1.0, 1.8], [-3.0, 10.0]]
    )
    mean = np.array([3.1, 1.1, 0.12, 0.13, 1.0])
    std = (bounds[:, 1] - bounds[:, 0]) / 3.5
    folder.mkdir(parents=True, exist_ok=True)
    winner = None
    for it in range(7):
        pop = np.clip(rng.normal(mean, std, (env.num_envs, len(mean))), *bounds.T)
        pop[0] = 0
        if winner is not None:
            pop[1] = winner
        env._whip_params = torch.tensor(pop, device=env.device, dtype=torch.float32)
        env.motion_manager.motion_ids.fill_(2)
        env.motion_manager.motion_times.fill_((it % 3) * 0.0333)
        obs, _ = env.reset(disable_motion_resample=True, sample_flat=True)
        err = torch.zeros(env.num_envs, device=env.device)
        peak = err.clone()
        for _ in range(94):
            td = evaluator.agent.obs_dict_to_tensordict(
                evaluator.agent.add_agent_info_to_obs(obs)
            )
            obs, *_ = env.step(evaluator._policy_action(td))
            e = (
                env.context.current.rigid_body_pos
                - env.context.mimic.ref_state.rigid_body_pos
            ).norm(dim=-1)
            peak = torch.maximum(peak, e.max(1).values)
            err += e.mean(1) / 94
        cost = (peak + 1.8 * err).cpu().numpy()
        elite = np.argsort(cost)[: max(5, env.num_envs // 12)]
        i = elite[0]
        winner = pop[i].copy()
        rec = dict(
            parameters=winner.tolist(),
            peak_error_m=float(peak[i]),
            mean_error_m=float(err[i]),
            iteration=it,
        )
        (folder / "tail_drive.json").write_text(json.dumps(rec, indent=2))
        print("tail refinement", rec, flush=True)
        mean = pop[elite].mean(axis=0)
        std = np.maximum(pop[elite].std(axis=0), (bounds[:, 1] - bounds[:, 0]) * 0.028)
