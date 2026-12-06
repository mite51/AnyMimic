"""Replay matched clean, fixed-drop and held-out-drop trials in one Isaac scene."""

import json
import os
from pathlib import Path
import numpy as np
import torch
import warp as wp
from quadruped.evaluate import ActionEvaluator
from study.features import mask_load_channels, pretrained_neutral_loads


class StudyEvaluator(ActionEvaluator):
    @torch.no_grad()
    def simple_test_policy(self, collect_metrics=False):
        env = self.env
        sim = env.simulator
        assert env.num_envs == 48
        names = list(env.robot_config.kinematic_info.body_names)
        motions = list(json.loads(Path("character.json").read_text())["motions"])
        rig = Path(os.environ["STUDY_RESULT"])
        output = Path(os.environ["STUDY_OUTPUT"])
        neutral = (
            pretrained_neutral_loads().to(env.device)
            if os.environ.get("STUDY_MASK_REFLEX") == "1"
            else None
        )
        specs = sim._proj_config.get_shape_specs()
        balls = sim._projectile_objects
        masses = [float(wp.to_torch(b.data.body_mass).flatten()[0]) for b in balls]
        assert len(balls) == 3 and np.allclose(masses, 1250, rtol=0.0001)
        assert all(
            s.shape_type == "sphere" and abs(s.radius - 0.3) < 1e-5 for s in specs
        )
        for epoch in map(int, os.environ["STUDY_EPOCHS"].split(",")):
            directory = output / str(epoch)
            directory.mkdir(parents=True, exist_ok=True)
            self.agent.load(
                rig / f"epoch_{epoch}.ckpt", load_env=False, load_training_state=False
            )
            self.agent.eval()
            for motion, action_name in enumerate(motions):
                path = directory / f"{action_name}.npz"
                if path.exists():
                    continue
                torch.manual_seed(91237 + motion)
                np.random.seed(91237 + motion)
                phases = torch.linspace(
                    0.0, 0.1 if action_name == "jump" else 0.4, 16, device=env.device
                )
                env.motion_manager.motion_ids.fill_(motion)
                env.motion_manager.motion_times.copy_(phases.repeat(3))
                obs, _ = env.reset(disable_motion_resample=True, sample_flat=True)
                sim._reset_projectiles(torch.arange(48, device=env.device))
                seconds = float(
                    env.motion_lib.get_motion_length(env.motion_manager.motion_ids)[0]
                )
                count = int((seconds - float(phases[-1])) / env.dt) - 2
                schedule = np.array(
                    [19, 55] if action_name == "jump" else [12, 59, 106]
                )
                release = np.tile(schedule, (32, 1))
                lateral = np.tile(
                    np.array([0.04, -0.07, 0.09])[: len(schedule)], (32, 1)
                )
                # Fixed across seeds, policies and checkpoints. All validation offsets
                # are outside the training [-0.15, +0.15] metre lateral range.
                rng = np.random.default_rng(5163 + motion)
                release[16:] += rng.choice([-6, -4, 4, 6], size=(16, len(schedule)))
                lateral[16:] = rng.uniform(
                    0.18, 0.32, (16, len(schedule))
                ) * rng.choice([-1, 1], (16, len(schedule)))
                trace = {
                    k: []
                    for k in (
                        "pos",
                        "rot",
                        "ref",
                        "contacts",
                        "ref_contacts",
                        "done",
                        "spheres",
                    )
                }
                for frame in range(count):
                    for slot in range(len(schedule)):
                        indices = np.flatnonzero(release[:, slot] == frame)
                        if not len(indices):
                            continue
                        ids = torch.as_tensor(indices + 16, device=env.device)
                        state = sim.get_robot_state()
                        pos = state.rigid_body_pos[ids]
                        target = (
                            0.65 * pos[:, names.index("spine")]
                            + 0.35 * pos[:, names.index("chest")]
                        )
                        target[:, :2] += (
                            0.47
                            * env.context.mimic.ref_state.rigid_body_vel[ids, 0, :2]
                        )
                        target[:, 0] += torch.as_tensor(
                            lateral[indices, slot],
                            device=env.device,
                            dtype=target.dtype,
                        )
                        target[:, 2] += 1.75
                        identity = torch.zeros((len(ids), 4), device=env.device)
                        identity[:, 3] = 1.0
                        zeros = torch.zeros_like(target)
                        sim._set_projectile_root_states(
                            torch.full_like(ids, slot),
                            target,
                            identity,
                            zeros,
                            zeros,
                            ids,
                        )
                        sim._proj_throw_time[ids, slot] = sim._proj_sim_time[ids]
                    self.agent.pre_collect_step(frame)
                    td = self.agent.obs_dict_to_tensordict(
                        self.agent.add_agent_info_to_obs(obs)
                    )
                    if neutral is not None:
                        td["minibrain_features"] = mask_load_channels(
                            td["minibrain_features"], neutral
                        )
                    obs, _, done, _, _ = env.step(self._policy_action(td))
                    state = sim.get_robot_state()
                    ref = env.context.mimic.ref_state
                    values = (
                        state.rigid_body_pos,
                        state.rigid_body_rot,
                        ref.rigid_body_pos,
                        state.rigid_body_contacts,
                        ref.rigid_body_contacts,
                        done,
                        torch.stack(
                            [wp.to_torch(b.data.root_state_w)[16:] for b in balls],
                            dim=1,
                        ),
                    )
                    for key, value in zip(trace, values):
                        trace[key].append(value.cpu().numpy().copy())
                tmp = path.with_suffix(".part.npz")
                np.savez_compressed(
                    tmp,
                    **{k: np.asarray(v) for k, v in trace.items()},
                    starts=phases.cpu().numpy(),
                    drops=release,
                    lateral=lateral,
                    radii=[s.radius for s in specs],
                    masses=masses,
                    mask_at_inference=neutral is not None,
                    dt=env.dt,
                    body_names=names,
                )
                tmp.replace(path)
                print(
                    f"Recorded {rig.name}, update {epoch}, {action_name}, {count} frames",
                    flush=True,
                )
