"""Record vertical drops onto the free-running policy in the Isaac Lab scene."""

import json
import os
from pathlib import Path

import numpy as np
import torch
import warp as wp

from quadruped.evaluate import ActionEvaluator


class ImpactEvaluator(ActionEvaluator):
    @torch.no_grad()
    def simple_test_policy(self, collect_metrics=False):
        env = self.env
        sim = env.simulator
        self.agent.eval()
        names = list(env.robot_config.kinematic_info.body_names)
        motions = list(json.loads(Path("character.json").read_text())["motions"])
        mass = float(os.environ.get("SPINE_SPHERE_KG", "500"))
        folder = Path("reports") / (
            "heavy-drops" if mass == 500 else f"heavy-drops-{mass:g}kg"
        )
        folder = Path(os.environ.get("SPINE_OUT", folder))
        folder.mkdir(parents=True, exist_ok=True)
        pool = sim._projectile_objects
        specs = sim._proj_config.get_shape_specs()
        phase_panel = os.environ.get("SPINE_PHASE_PANEL") == "1"
        assert (
            env.num_envs == (32 if phase_panel else 1)
            and len(pool) == 3
            and all(s.shape_type == "sphere" for s in specs)
        )
        masses = [float(wp.to_torch(obj.data.body_mass).flatten()[0]) for obj in pool]
        assert np.allclose(masses, mass, rtol=0.01), masses
        indices = torch.arange(16 if phase_panel else 1, device=env.device)
        zeros = torch.zeros((len(indices), 3), device=env.device)
        identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=env.device).expand(
            len(indices), -1
        )
        for motion_id, name in enumerate(motions):
            env.motion_manager.motion_ids.fill_(motion_id)
            span = (0.10 if name == "jump" else 0.40) if phase_panel else 0.0
            starts = torch.linspace(0.0, span, len(indices), device=env.device)
            env.motion_manager.motion_times.copy_(
                starts.repeat(2) if phase_panel else starts
            )
            obs, _ = env.reset(disable_motion_resample=True, sample_flat=True)
            sim._reset_projectiles(torch.arange(env.num_envs, device=env.device))
            count = min(
                151,
                int(
                    float(
                        env.motion_lib.get_motion_length(env.motion_manager.motion_ids)[
                            0
                        ]
                    )
                    / env.dt
                    - span / env.dt
                )
                - 2,
            )
            schedule = [12, 59, 106] if name != "jump" else [19, 55]
            trace = {
                k: [] for k in ("pos", "rot", "ref", "spheres", "contacts", "done")
            }
            for f in range(count):
                if f in schedule:
                    slot = schedule.index(f)
                    state = sim.get_robot_state()
                    pos = state.rigid_body_pos[indices]
                    target = (
                        0.65 * pos[:, names.index("spine")]
                        + 0.35 * pos[:, names.index("chest")]
                    )
                    # Aim ahead of a travelling animal, then release from rest.
                    v = env.context.mimic.ref_state.rigid_body_vel[indices, 0, :2]
                    target[:, :2] += 0.47 * v
                    target[:, 0] += (0.04, -0.07, 0.09)[slot]
                    target[:, 2] += 1.75
                    sim._set_projectile_root_states(
                        torch.full_like(indices, slot),
                        target,
                        identity,
                        zeros,
                        zeros,
                        indices,
                    )
                    sim._proj_throw_time[indices, slot] = sim._proj_sim_time[indices]
                self.agent.pre_collect_step(f)
                td = self.agent.obs_dict_to_tensordict(
                    self.agent.add_agent_info_to_obs(obs)
                )
                obs, _, done, _, _ = env.step(self._policy_action(td))
                state = sim.get_robot_state()
                for k, val in (
                    ("pos", state.rigid_body_pos),
                    ("rot", state.rigid_body_rot),
                    ("ref", env.context.mimic.ref_state.rigid_body_pos),
                    ("contacts", state.rigid_body_contacts),
                    ("done", done),
                ):
                    trace[k].append(val.cpu().numpy().copy())
                balls = torch.stack(
                    [wp.to_torch(b.data.root_state_w)[indices] for b in pool], dim=1
                )
                trace["spheres"].append(
                    (balls if phase_panel else balls[0]).cpu().numpy().copy()
                )
            np.savez_compressed(
                folder / (name + ".npz"),
                **{k: np.asarray(v) for k, v in trace.items()},
                dt=env.dt,
                body_names=names,
                radii=[s.radius for s in specs],
                masses=masses,
                drops=schedule,
                starts=starts.cpu().numpy(),
            )
            print(
                f"Recorded {name}: {count} frames, {len(schedule)} drops, masses {masses}",
                flush=True,
            )
