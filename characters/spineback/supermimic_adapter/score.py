"""Replay a local actor checkpoint over 16 starts per clip without fall resets."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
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
from supermimic_adapter.metrics import analyze


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="Directory containing run.json"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Directory containing actor.pt and world_model.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--physics-substeps",
        type=int,
        help="Explicit physics override for a diagnostic replay",
    )
    parser.add_argument(
        "--line-search-iterations",
        type=int,
        help="Explicit solver override for a diagnostic replay",
    )
    parser.add_argument(
        "--bound-actions",
        action="store_true",
        help="Explicit post-hoc bounded-action evaluation, or inferred from run.json",
    )
    parser.add_argument(
        "--horizon",
        choices=("clip", "study"),
        default="clip",
        help="Use the original clip-end pilot or the recorded long-study control-step counts",
    )
    parser.add_argument(
        "--motions",
        type=Path,
        help="Override reference location for a relocated checkpoint",
    )
    args = parser.parse_args()
    if any(
        v is not None and v < 1
        for v in (args.physics_substeps, args.line_search_iterations)
    ):
        parser.error("Physics substeps and line-search iterations must be positive")
    run = json.loads((args.run / "run.json").read_text())
    collision_model = mujoco.MjModel.from_xml_path(
        str(CHARACTER / "assets/spineback.xml")
    )
    cfg = load_runner_cfg({"runner_cfg": run["runner"]})
    args.output.mkdir(parents=True, exist_ok=True)
    device = setup_device()
    torch.manual_seed(run["seed"])
    motion_files = run["motion_files"]
    if args.motions is not None:
        motion_files = [str(args.motions / Path(f).name) for f in motion_files]
    environment_cfg = env_cfg(
        motion_files,
        play=True,
        recipe=run.get("recipe_version", "legacy"),
        solver_iterations=run.get("solver_iterations", 10),
        physics_substeps=args.physics_substeps or run.get("physics_substeps", 4),
        line_search_iterations=args.line_search_iterations
        or run.get("line_search_iterations", 20),
    )
    environment_cfg.seed = run["seed"]
    # All trials run to clip end after losing balance; no automatic fall resets.
    environment_cfg.terminations = {}
    # Match nominal rig properties; training retains the upstream randomization.
    environment_cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    environment_cfg.events["base_com"].params["ranges"] = {
        i: (0.0, 0.0) for i in range(3)
    }
    environment_cfg.events["encoder_bias"].params["bias_range"] = (0.0, 0.0)
    env = create_env(environment_cfg, 16, device)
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
        action_scale, action_offset = extract_action_scale_offset(env)
        torch.testing.assert_close(wm.dynamics.action_scale, action_scale)
        torch.testing.assert_close(wm.dynamics.action_offset, action_offset)
        actor = build_actor(cfg, wm, device)
        actor.load_state_dict(
            torch.load(
                args.checkpoint / "actor.pt", map_location=device, weights_only=True
            )
        )
        actor.eval()
        bounded = run.get("bounded_actions", False) or args.bound_actions
        if bounded:
            bound_actor(actor, env)
        base = env.unwrapped
        command = base.command_manager.get_term("motion")
        results = {
            "comparison_eligible": False,
            "recipe_version": run.get("recipe_version", "legacy"),
            "actor_obs": cfg.actor_obs,
            "history_length": cfg.history_length,
            "bounded_actions": bounded,
            "reset_observations_refreshed": True,
            "physics_hz": round(1 / environment_cfg.sim.mujoco.timestep),
            "line_search_iterations": environment_cfg.sim.mujoco.ls_iterations,
            "simulator": "MuJoCo-Warp",
            "checkpoint_sha256": hashlib.sha256(
                (args.checkpoint / "actor.pt").read_bytes()
            ).hexdigest(),
            "world_model_sha256": hashlib.sha256(
                (args.checkpoint / "world_model.pt").read_bytes()
            ).hexdigest(),
            "actions": {},
            "horizon": args.horizon,
        }
        first = 0
        for clip, name in enumerate(command.motion.motion_names):
            env.reset()
            offsets = np.rint(np.linspace(0, 3 if name == "jump" else 12, 16)).astype(
                int
            )
            for i, offset in enumerate(offsets):
                command.reset_to_frame(
                    torch.tensor([i], device=device), first + int(offset)
                )
            refresh_after_frame_reset(env)
            history = None
            traces = {k: [] for k in ("pos", "quat_wxyz", "reference", "actions")}
            max_target_violation = torch.zeros(env.num_envs, device=device)
            target_limits = base.scene["robot"].data.joint_pos_limits[0]
            prediction_errors = []
            count = (
                int(command.motion.motion_ends[clip]) - first - int(offsets.max()) - 2
            )
            if args.horizon == "study":
                count = min(
                    count, {"walk": 201, "run": 175, "stalk": 194, "jump": 90}[name]
                )
            for control_step in range(count):
                obs = env.get_observations()
                full = obs["full_state"]
                rep = wm.representation.represent(full)
                aux = wm.representation.extract_aux_state(full)
                sensor = wm.representation.compute_actor_sensor(
                    rep,
                    wm.sim_context.read(base),
                    aux_state=aux,
                    sim_actor_obs=obs["actor"] if cfg.actor_obs == "proprio" else None,
                    noisy=False,
                )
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
                actions = actor(build_actor_obs_td(goals, history))
                targets = actions * action_scale + action_offset
                violation = (
                    torch.maximum(
                        target_limits[:, 0] - targets, targets - target_limits[:, 1]
                    )
                    .clamp(min=0)
                    .amax(-1)
                )
                max_target_violation = torch.maximum(max_target_violation, violation)
                pred_aux, pred_rep = wm.dynamics(
                    rep, actions, aux, wm.sim_context.read(base)
                )
                predicted = wm.representation.reconstruct_full_state(pred_aux, pred_rep)
                next_obs, _, _, _ = env.step(actions)
                actual = next_obs["full_state"]
                check_simulation(actual, actions, args.output, name, control_step)
                joints = env.num_actions
                prediction_errors.append(
                    torch.stack(
                        [
                            (predicted[:, :3] - actual[:, :3]).square().mean(),
                            (predicted[:, 7 : 7 + joints] - actual[:, 7 : 7 + joints])
                            .square()
                            .mean(),
                            (predicted[:, 13 + joints :] - actual[:, 13 + joints :])
                            .square()
                            .mean(),
                        ]
                    )
                    .cpu()
                    .numpy()
                )
                for key, tensor in (
                    ("pos", command.robot_body_pos_w - base.scene.env_origins[:, None]),
                    ("quat_wxyz", command.robot_body_quat_w),
                    ("reference", command.body_pos_w - base.scene.env_origins[:, None]),
                    ("actions", actions),
                ):
                    traces[key].append(tensor.cpu().numpy().copy())
            trace = {k: np.array(v) for k, v in traces.items()}
            np.savez_compressed(
                args.output / f"{name}.npz",
                **trace,
                dt=base.step_dt,
                starts_frames=offsets,
                body_names=command.cfg.body_names,
            )
            trace.update(
                dt=base.step_dt,
                starts_frames=offsets,
                body_names=command.cfg.body_names,
            )
            results["actions"][name] = analyze(collision_model, trace)
            results["actions"][name]["max_commanded_joint_limit_violation_rad"] = float(
                max_target_violation.max()
            )
            if bounded and max_target_violation.max() > 1e-5:
                raise RuntimeError(
                    "Bounded actor commanded a target outside joint limits"
                )
            rms = np.sqrt(np.mean(prediction_errors, axis=0))
            results["actions"][name]["one_step_dynamics_error"] = {
                "root_position_rmse_m": float(rms[0]),
                "joint_position_rmse_rad": float(rms[1]),
                "joint_velocity_rmse_rad_s": float(rms[2]),
                "note": "Frozen world-model prediction of the next measured state under the same actor action; nominal simulator parameters",
            }
            first = int(command.motion.motion_ends[clip])
        (args.output / "summary.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(results, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
