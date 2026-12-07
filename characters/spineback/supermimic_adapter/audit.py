"""Measure action conditioning, real/imagined reward parity and rollout drift.

Uses frozen saved weights and measured simulator transitions. Prediction horizons
replay the same real actions open-loop, separating model error from policy error.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from supermimic.runners.run_config import load_runner_cfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.helpers import extract_action_scale_offset

from supermimic_adapter.env import CHARACTER, env_cfg
from supermimic_adapter.control import (
    bound_actor,
    check_simulation,
    refresh_after_frame_reset,
)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--motions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=96, type=int)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Steps must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run = json.loads((args.run / "run.json").read_text())
    cfg = load_runner_cfg({"runner_cfg": run["runner"]})
    files = [args.motions / Path(p).name for p in run["motion_files"]]
    ecfg = env_cfg(
        files,
        play=True,
        recipe=run.get("recipe_version", "legacy"),
        solver_iterations=run.get("solver_iterations", 10),
        physics_substeps=run.get("physics_substeps", 4),
        line_search_iterations=run.get("line_search_iterations", 20),
    )
    ecfg.terminations = {}
    ecfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    ecfg.events["base_com"].params["ranges"] = {i: (0.0, 0.0) for i in range(3)}
    ecfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    device = setup_device()
    torch.manual_seed(run["seed"])
    env = create_env(ecfg, 4, device)
    report = {
        "reset_observations_refreshed": True,
        "recipe": run.get("recipe_version", "legacy"),
        "actions": {},
        "actor_sha256": hashlib.sha256(
            (args.checkpoint / "actor.pt").read_bytes()
        ).hexdigest(),
        "prediction_protocol": "Same measured actions, open-loop predictions at 1/8/32 steps; windows start every 16 measured steps; four exact reset starts per clip; no fall resets",
    }
    try:
        wm = build_world_model(cfg, env, device)
        wm.load_bundle(
            torch.load(
                args.checkpoint / "world_model.pt",
                map_location=device,
                weights_only=True,
            )
        )
        wm.dynamics.eval()
        scale, offset = extract_action_scale_offset(env)
        torch.testing.assert_close(wm.dynamics.action_scale, scale)
        torch.testing.assert_close(wm.dynamics.action_offset, offset)
        actor = build_actor(cfg, wm, device)
        actor.load_state_dict(
            torch.load(
                args.checkpoint / "actor.pt", map_location=device, weights_only=True
            )
        )
        actor.eval()
        if run.get("bounded_actions", False):
            bound_actor(actor, env)
        rep = wm.representation
        base = env.unwrapped
        command = base.command_manager.get_term("motion")
        drives = json.loads((CHARACTER / "assets/drives.json").read_text())
        # Compare the penalty for the SAME joint-target trajectory in old/new units.
        # This is a conditioning diagnostic, not a claim that reference PD can track it.
        first = 0
        for clip, name in enumerate(command.motion.motion_names):
            with np.load(args.motions / f"{name}.npz") as exported:
                reference = exported["joint_pos"]
                scale = np.array(
                    [
                        0.25 * drives[j]["effort_limit"] / drives[j]["stiffness"]
                        for j in exported["joint_names"].tolist()
                    ]
                )
            penalties = {
                label: float((0.1 * np.diff(reference / s, axis=0) ** 2).sum(-1).mean())
                for label, s in (("legacy", scale), ("one_radian", 1.0))
            }
            env.reset()
            for i, offset in enumerate((0, 1, 2, 3)):
                command.reset_to_frame(torch.tensor([i], device=device), first + offset)
            refresh_after_frame_reset(env)
            states, actions, contexts, reward_errors = [], [], [], []
            kinematic_errors, sensor_errors = [], []
            history = None
            count = min(args.steps, int(command.motion.motion_ends[clip]) - first - 5)
            for control_step in range(count):
                obs = env.get_observations()
                state = obs["full_state"].clone()
                r, aux = rep.represent(state), rep.extract_aux_state(state)
                ctx = wm.sim_context.read(base)
                sensor = rep.compute_actor_sensor(
                    r,
                    ctx,
                    aux_state=aux,
                    sim_actor_obs=obs["actor"] if cfg.actor_obs == "proprio" else None,
                )
                bodies = rep.world_frame_bodies(aux, r)
                kinematic_errors.append(
                    torch.stack(
                        [
                            (
                                bodies[0]
                                - (
                                    command.robot_body_pos_w
                                    - base.scene.env_origins[:, None]
                                )
                            )
                            .abs()
                            .max(),
                            (bodies[2] - command.robot_body_lin_vel_w).abs().max(),
                            (bodies[3] - command.robot_body_ang_vel_w).abs().max(),
                        ]
                    ).cpu()
                )
                if cfg.actor_obs == "proprio":
                    synthesized = rep.compute_actor_sensor(
                        r,
                        ctx,
                        aux_state=aux,
                        joint_state=rep.joint_state(r),
                        last_action=base.action_manager.action,
                    )
                    sensor_errors.append((synthesized - obs["actor"]).abs().max().cpu())
                history = (
                    sensor[:, None].repeat(1, cfg.history_length, 1)
                    if history is None
                    else torch.cat([history[:, 1:], sensor[:, None]], dim=1)
                )
                goals = {
                    s.name: s.extract_training_goal(
                        command.motion, command.time_steps, aux
                    )
                    for s in actor.task_specs
                    if cfg.slot_mix.get(s.name, 0) > 0
                }
                action = actor(build_actor_obs_td(goals, history))
                target = tuple(
                    t.clone() for t in command.motion.body_state(command.time_steps)
                )
                previous = base.action_manager.action.clone()
                next_obs, reward, _, _ = env.step(action)
                nxt = next_obs["full_state"]
                check_simulation(nxt, action, args.output.parent, name, control_step)
                nr, na = rep.represent(nxt), rep.extract_aux_state(nxt)
                analytic_reward = rep.compute_wm_reward_from_reference(
                    nr, na, rep.joint_state(nr), action, previous, *target
                )
                reward_errors.append((analytic_reward - reward).abs().cpu())
                states.append(state)
                actions.append(action.clone())
                contexts.append(ctx.clone())
            states.append(env.get_observations()["full_state"].clone())
            predictions = {}
            for horizon in (1, 8, 32):
                errors = []
                for start in range(0, count - horizon + 1, 16):
                    r, aux = (
                        rep.represent(states[start]),
                        rep.extract_aux_state(states[start]),
                    )
                    for t in range(start, start + horizon):
                        aux, r = wm.dynamics(r, actions[t], aux, contexts[t])
                    predicted = rep.reconstruct_full_state(aux, r)
                    actual = states[start + horizon]
                    predicted_pos = rep.world_frame_bodies(aux, r)[0]
                    actual_pos = rep.world_frame_bodies(
                        rep.extract_aux_state(actual), rep.represent(actual)
                    )[0]
                    errors.append(
                        torch.stack(
                            [
                                (predicted[:, :3] - actual[:, :3]).square().mean(),
                                (
                                    predicted[:, 7 : 7 + env.num_actions]
                                    - actual[:, 7 : 7 + env.num_actions]
                                )
                                .square()
                                .mean(),
                                (predicted_pos - actual_pos).square().sum(-1).mean(),
                            ]
                        ).cpu()
                    )
                if errors:
                    rms = torch.stack(errors).mean(0).sqrt().tolist()
                    predictions[str(horizon)] = dict(
                        zip(
                            ("root_rmse_m", "joint_rmse_rad", "body_distance_rms_m"),
                            rms,
                        )
                    )
            error = torch.cat(reward_errors)
            report["actions"][name] = {
                "steps": count,
                "reference_action_rate_penalty": penalties,
                "maximum_positive_tracking_reward": 5.0,
                "real_vs_analytic_reward_abs_error_max": float(error.max()),
                "real_vs_analytic_reward_abs_error_mean": float(error.mean()),
                "real_vs_differentiable_kinematics_max_error": dict(
                    zip(
                        (
                            "body_position_m",
                            "body_linear_velocity_m_s",
                            "body_angular_velocity_rad_s",
                        ),
                        torch.stack(kinematic_errors).max(0).values.tolist(),
                    )
                ),
                "real_vs_synthesized_sensor_max_error": float(
                    torch.stack(sensor_errors).max()
                )
                if sensor_errors
                else None,
                "open_loop_prediction": predictions,
            }
            first = int(command.motion.motion_ends[clip])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
