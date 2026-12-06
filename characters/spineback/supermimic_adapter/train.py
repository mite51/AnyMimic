"""Run the official learner with Spineback references; logs stay local by default."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

import torch
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device

from supermimic_adapter.env import env_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=160)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Small networks and batches; not a study run",
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("iterations and num-envs must be positive")
    files = [
        args.motions.resolve() / f"{a}.npz" for a in ("walk", "run", "stalk", "jump")
    ]
    for file in files:
        if not file.is_file():
            parser.error(f"Missing reference: {file}; run export first")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    device = setup_device()
    if not device.startswith("cuda"):
        raise RuntimeError(
            "SuperMimic training requires GPU access; no CUDA device is visible"
        )
    torch.manual_seed(args.seed)
    cfg = env_cfg(files)
    cfg.seed = args.seed
    runner_cfg = SuperMimicRunnerCfg(
        max_iterations=args.iterations,
        sampling_mode="uniform",
        run_name="anymimic-spineback",
        log_interval=10,
        save_interval=max(1, args.iterations - 1),
    )
    if args.smoke:
        runner_cfg.dynamics_hidden_dims = (128, 128)
        runner_cfg.actor_hidden_dims = (128, 128)
        runner_cfg.critic_hidden_dims = (128, 64)
        runner_cfg.wm.batch_size = 32
        runner_cfg.wm.num_batches = 1
        runner_cfg.wm.horizon = 2
        runner_cfg.policy.batch_size = 32
        runner_cfg.policy.horizon = 4
        runner_cfg.buffer_size = 64
        runner_cfg.replay_ratio = 1
    (args.output / "run.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "num_envs": args.num_envs,
                "smoke": args.smoke,
                "runner": asdict(runner_cfg),
                "motion_files": [str(f) for f in files],
                "comparison_eligible": False,
                "note": "MuJoCo-Warp adapter pilot; not matched to the Isaac Lab PPO study",
            },
            indent=2,
        )
        + "\n"
    )
    os.chdir(args.output)
    if os.environ["WANDB_MODE"] in {"disabled", "offline"}:
        # The upstream artifact helper calls the live W&B API even in disabled
        # mode. Keep local runs local, including its artifact-pruning path.
        import supermimic.runners.supermimic_runner as runner_module

        runner_module.log_model_artifact = lambda *args, **kwargs: None
    env = create_env(cfg, args.num_envs, device)
    try:
        runner = SuperMimicRunner(
            env, runner_cfg, task_id="SuperMimic-GenCoord-Spineback", device=device
        )
        initial_actor = [
            p.detach().cpu().clone() for p in runner.policy_learner.actor.parameters()
        ]
        initial_dynamics = [
            p.detach().cpu().clone()
            for p in runner.world_model_learner.dynamics.parameters()
        ]
        started = time.monotonic()
        runner.run()
        final = args.output / "final"
        final.mkdir(exist_ok=True)
        actor = runner.policy_learner.actor
        dynamics = runner.world_model_learner.dynamics
        torch.save(actor.state_dict(), final / "actor.pt")
        torch.save(runner._wm.bundle(), final / "world_model.pt")
        # Fresh modules must accept the saved tensors before reporting success.
        from supermimic.runners.supermimic_runner import build_actor

        reloaded = build_actor(runner_cfg, runner._wm, device)
        reloaded.load_state_dict(
            torch.load(final / "actor.pt", weights_only=True, map_location=device)
        )
        changed = lambda module, before: sum(
            not torch.equal(p.detach().cpu(), q)
            for p, q in zip(module.parameters(), before, strict=True)
        )
        result = {
            "status": "completed",
            "iterations": args.iterations,
            "num_envs": args.num_envs,
            "environment_transitions": args.iterations * args.num_envs,
            "learner_loop_seconds": time.monotonic() - started,
            "actor_changed_tensors": changed(actor, initial_actor),
            "dynamics_changed_tensors": changed(dynamics, initial_dynamics),
            "all_parameters_finite": all(
                torch.isfinite(p).all().item()
                for module in (actor, dynamics)
                for p in module.parameters()
            ),
            "actor_reload": "passed",
            "comparison_eligible": False,
        }
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        if not result["all_parameters_finite"]:
            raise RuntimeError("Training produced nonfinite parameters; see result.json")
    finally:
        env.close()


if __name__ == "__main__":
    main()
