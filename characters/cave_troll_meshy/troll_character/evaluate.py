"""A finite reference-tracking trial through the native checkpoint loader."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from protomotions.agents.evaluators.mimic_evaluator import MimicEvaluator


class WalkEvaluator(MimicEvaluator):
    def _update_motion_sampling_weights(self):
        # Resume triggers an evaluation even with periodic evaluation disabled.
        # There is no sampling choice for the single training walk.
        if (
            self.env.motion_lib.num_motions() > 1
            and self.config.eval_metrics_every is not None
        ):
            super()._update_motion_sampling_weights()

    @torch.no_grad()
    def simple_test_policy(self, collect_metrics=False):
        target = os.environ.get("TROLL_ROLLOUT")
        if not target:
            return super().simple_test_policy(collect_metrics)
        steps = int(os.environ.get("TROLL_STEPS", "475"))
        env = self.env
        self.agent.eval()
        seed = int(os.environ.get("TROLL_SEED", "100"))
        # Each reset gets an independently sampled phase in the first stride.
        trial_seeds = np.arange(seed, seed + env.num_envs)
        phases = np.array(
            [np.random.default_rng(s).uniform(0, 38 / 24) for s in trial_seeds]
        )
        controls = os.environ.get("TROLL_CONTROLS") == "1"
        if controls and env.num_envs < 4:
            raise ValueError("Use at least four environments for paired control trials")
        labels = ["policy"] * env.num_envs
        if controls:
            labels[-3:] = ["reference_PD", "drives_disabled", "lateral_push"]
            phases[-3:] = phases[0]
            trial_seeds[-3:] = trial_seeds[0]
        env.motion_manager.motion_ids.zero_()
        env.motion_manager.motion_times.copy_(
            torch.as_tensor(phases, device=env.device)
        )
        obs, _ = env.reset(disable_motion_resample=True, sample_flat=True)
        body_masses = env.simulator.get_robot_body_masses()[0]
        if controls:
            offline_id = torch.tensor([env.num_envs - 2], device=env.device)
            env.simulator.set_joint_gain_scale(
                torch.zeros(1, env.robot_config.number_of_actions, device=env.device),
                offline_id,
            )
            robot = env.simulator._robot
            pelvis_id = torch.tensor(
                [robot.body_names.index("pelvis")], device=env.device
            )
            push_id = torch.tensor([env.num_envs - 1], device=env.device)
            push_step = min(90, steps // 2)
            force = torch.zeros(1, 1, 3, device=env.device)
            force[..., 0] = body_masses.sum() * 0.18 / env.dt
        positions, rotations, references, contacts, dones, efforts = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for step in range(steps):
            self.agent.pre_collect_step(step)
            td = self.agent.obs_dict_to_tensordict(
                self.agent.add_agent_info_to_obs(obs)
            )
            action = self._policy_action(td)
            if os.environ.get("TROLL_ZERO_RESIDUAL"):
                action = torch.zeros_like(action)
            if controls:
                action[-3] = 0.0
                if step == push_step:
                    robot.permanent_wrench_composer.add_forces_and_torques_index(
                        forces=force,
                        body_ids=pelvis_id,
                        env_ids=push_id,
                        is_global=True,
                    )
                elif step == push_step + 1:
                    robot.permanent_wrench_composer.reset(env_ids=push_id)
            obs, _, done, _, _ = env.step(action)
            screenshot = os.environ.get("TROLL_VIEW_FRAME")
            if screenshot and step == steps // 2:
                env.simulator._write_viewport_to_file(str(Path(screenshot).resolve()))
            state = env.simulator.get_robot_state()
            positions.append(state.rigid_body_pos.cpu().numpy().copy())
            rotations.append(state.rigid_body_rot.cpu().numpy().copy())
            references.append(
                env.context.mimic.ref_state.rigid_body_pos.cpu().numpy().copy()
            )
            contacts.append(state.rigid_body_contacts.cpu().numpy().copy())
            dones.append(done.cpu().numpy().copy())
            efforts.append(state.dof_forces.cpu().numpy().copy())
        pos = np.stack(positions)
        ref = np.stack(references)
        contact = np.stack(contacts)
        effort = np.stack(efforts)
        names = env.robot_config.kinematic_info.body_names
        limits = np.array(
            [
                env.robot_config.control.control_info[j].effort_limit
                for j in env.robot_config.kinematic_info.dof_names
            ]
        )
        duration = (steps - 1) * env.dt
        # Body positions and reference positions share each environment's spawn origin.
        delta = pos[-1, :, 0, :2] - pos[0, :, 0, :2]
        travel = ref[-1, :, 0, :2] - ref[0, :, 0, :2]
        direction = travel / np.maximum(
            np.linalg.norm(travel, axis=1, keepdims=True), 1e-8
        )
        falls = (pos[:, :, names.index("head"), 2] < 1.6) | (pos[:, :, 0, 2] < 0.57)
        done = np.stack(dones).astype(bool)
        records = []
        for i in range(env.num_envs):
            slip = []
            strikes = {}
            for side in ("L", "R"):
                foot, toe = [names.index(n + "_" + side) for n in ("foot", "toe")]
                planted = contact[:, i, [foot, toe]].any(axis=1)
                strikes[side] = int(np.count_nonzero(~planted[:-1] & planted[1:]))
                # Horizontal displacement at the toe link's origin over each
                # contiguous toe-contact interval, excluding partial intervals.
                active = contact[:, i, toe].astype(bool)
                starts = np.flatnonzero(~active[:-1] & active[1:]) + 1
                ends = np.flatnonzero(active[:-1] & ~active[1:])
                for start in starts:
                    later = ends[ends >= start]
                    if later.size and later[0] > start + 1:
                        xy = pos[start : later[0] + 1, i, toe, :2]
                        slip.append(float(np.linalg.norm(xy - xy[0], axis=1).max()))
            records.append(
                dict(
                    mode=labels[i],
                    reset_seed=int(trial_seeds[i]),
                    phase_s=phases[i],
                    fell=bool(falls[:, i].any()),
                    first_done=int(np.argmax(done[:, i])) if done[:, i].any() else None,
                    displacement_m=float(delta[i] @ direction[i]),
                    forward_m_s=float(delta[i] @ direction[i] / duration),
                    reference_m_s=float(np.linalg.norm(travel[i]) / duration),
                    foot_strikes=strikes,
                    mean_body_error_m=float(
                        np.linalg.norm(pos[:, i] - ref[:, i], axis=-1).mean()
                    ),
                    median_toe_slip_m=float(np.median(slip)) if slip else None,
                    saturated_fraction=float(
                        (np.abs(effort[:, i]) >= 0.98 * limits).mean()
                    ),
                )
            )
        from troll_character.stance import stance_slip

        slips = stance_slip(pos, np.stack(rotations), contact, names)
        for record, slip in zip(records, slips):
            record["median_stance_slip_m"] = slip
            record["walk_gate_passed"] = bool(
                duration >= 10 * 38 / 24 - 1e-6
                and not record["fell"]
                and record["first_done"] is None
                and min(record["foot_strikes"].values()) >= 10
                and abs(record["forward_m_s"] / max(record["reference_m_s"], 1e-8) - 1)
                <= 0.15
                and record["mean_body_error_m"] < 0.05 * 3.2
                and slip is not None
                and slip < 0.05
            )
        out = Path(target)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out.with_suffix(".npz"),
            pos=pos,
            rot=rotations,
            ref=ref,
            contacts=contact,
            body_names=names,
            dt=env.dt,
            done=done,
        )
        out.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    steps=steps,
                    dt=env.dt,
                    seed=seed,
                    simulated_mass_kg=float(body_masses.sum()),
                    resets_after_initialization=0,
                    push_impulse_Ns=float(body_masses.sum() * 0.18)
                    if controls
                    else None,
                    trials=records,
                ),
                indent=2,
            )
        )
        print(f"Wrote {out} with {env.num_envs} continuous trials", flush=True)
