"""Time-budgeted driver around the pinned official SuperMimic learners.

The collection/replay/update order follows SuperMimicRunner.run (Apache-2.0,
HybridRobotics SuperMimic, revision recorded in runtime.lock). Timing and local
checkpoint handling are specific to the AnyMimic comparison.
"""

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

import torch
from supermimic.envs.world_model_env import sample_start
from supermimic.runners.supermimic_runner import (
    Ratio,
    SuperMimicRunner,
    SuperMimicRunnerCfg,
)
from supermimic.scripts.train_utils import create_env, setup_device

from supermimic_adapter.env import env_cfg
from supermimic_adapter.reference_init import initialize_actor
from supermimic_adapter.control import bound_actor


def check_finite(runner, output, stage, step):
    for label, module in (
        ("actor", runner.policy_learner.actor),
        ("dynamics", runner.world_model_learner.dynamics),
        ("critic", runner.policy_learner.critic),
    ):
        for name, tensor in list(module.named_parameters()) + list(
            module.named_buffers()
        ):
            if not torch.isfinite(tensor).all():
                failure = {
                    "stage": stage,
                    "step": step,
                    "module": label,
                    "tensor": name,
                }
                (output / "failure.json").write_text(
                    json.dumps(failure, indent=2) + "\n"
                )
                raise RuntimeError(f"Nonfinite state: {failure}")


def save_checkpoint(runner, output, progress):
    output.mkdir(parents=True, exist_ok=True)
    actor = runner.policy_learner.actor
    dynamics = runner.world_model_learner.dynamics
    finite = all(
        torch.isfinite(p).all().item()
        for module in (actor, dynamics, runner.policy_learner.critic)
        for p in module.parameters()
    )
    if not finite:
        raise RuntimeError(
            "Nonfinite trained parameters; refusing to publish a checkpoint"
        )
    torch.save(actor.state_dict(), output / "actor.pt")
    torch.save(runner._wm.bundle(), output / "world_model.pt")
    torch.save(runner.policy_learner.critic.state_dict(), output / "critic.pt")
    progress = dict(
        progress,
        all_parameters_finite=finite,
        checkpoint_sha256={
            name: hashlib.sha256((output / name).read_bytes()).hexdigest()
            for name in ("actor.pt", "world_model.pt", "critic.pt")
        },
    )
    (output / "result.json").write_text(json.dumps(progress, indent=2) + "\n")
    print("CHECKPOINT " + json.dumps(progress), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--budget-minutes", type=float, nargs="+", default=[5.18, 5.77, 36.9, 41.2]
    )
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--wm-batch", type=int, default=256)
    parser.add_argument("--policy-batch", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--recipe", choices=("legacy", "spineback-v2"), default="legacy"
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        choices=("walk", "run", "stalk", "jump"),
        default=["walk", "run", "stalk", "jump"],
    )
    parser.add_argument("--history-length", type=int)
    parser.add_argument("--actor-obs", choices=("rep_state", "proprio"))
    parser.add_argument("--solver-iterations", type=int, default=10)
    parser.add_argument("--debug-finite", action="store_true")
    parser.add_argument("--reference-init-steps", type=int, default=0)
    parser.add_argument("--bound-actions", action="store_true")
    parser.add_argument("--physics-substeps", type=int, default=4)
    parser.add_argument("--line-search-iterations", type=int, default=20)
    args = parser.parse_args()
    if args.reference_init_steps < 0:
        parser.error("Reference initialization steps must be nonnegative")
    if len(args.clips) != len(set(args.clips)):
        parser.error("Select each reference clip at most once")
    budgets = sorted(set(args.budget_minutes))
    if not budgets or any(not math.isfinite(b) or b <= 0 for b in budgets):
        parser.error("Budgets must be positive")
    if (
        min(
            args.num_envs,
            args.wm_batch,
            args.policy_batch,
            args.solver_iterations,
            args.physics_substeps,
            args.line_search_iterations,
        )
        < 1
    ):
        parser.error("Environment and batch counts must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run.json").exists():
        parser.error("Output already has a run.json; choose a fresh output directory")
    files = [args.motions.resolve() / f"{a}.npz" for a in args.clips]
    for path in files:
        if not path.is_file():
            parser.error(f"Missing reference: {path}")
    device = setup_device()
    if not device.startswith("cuda"):
        raise RuntimeError("No CUDA device visible")
    torch.manual_seed(args.seed)
    config = SuperMimicRunnerCfg(
        sampling_mode="return", run_name="anymimic-time-budget"
    )
    if args.recipe == "spineback-v2":
        config.actor_obs = "proprio"
        config.history_length = 10
    if args.actor_obs is not None:
        config.actor_obs = args.actor_obs
    if args.history_length is not None:
        config.history_length = args.history_length
    if config.history_length < 1 or (
        config.history_length > 1 and config.actor_obs != "proprio"
    ):
        parser.error(
            "History must be positive; multiple frames require --actor-obs proprio"
        )
    config.wm.batch_size = args.wm_batch
    config.policy.batch_size = args.policy_batch
    environment = env_cfg(
        files,
        recipe=args.recipe,
        solver_iterations=args.solver_iterations,
        physics_substeps=args.physics_substeps,
        line_search_iterations=args.line_search_iterations,
    )
    environment.seed = args.seed
    environment.commands["motion"].sampling_mode = "external"
    record = {
        "seed": args.seed,
        "recipe_version": args.recipe,
        "reference_init_steps": args.reference_init_steps,
        "bounded_actions": args.bound_actions,
        "check_finite_each_cycle": args.debug_finite,
        "solver_iterations": args.solver_iterations,
        "physics_substeps": args.physics_substeps,
        "line_search_iterations": args.line_search_iterations,
        "num_envs": args.num_envs,
        "gpu": torch.cuda.get_device_name(),
        "smoke": False,
        "runner": asdict(config),
        "motion_files": [p.name for p in files],
        "budget_minutes": budgets,
        "comparison_eligible": False,
        "timing_scope": "Synchronized collection and learner cycles; excludes environment/model setup, checkpoint I/O and evaluation; includes reference-pose initialization if enabled, learner warm-up and CUDA graph capture",
        "recipe": "Upstream network widths, horizons, return sampler and replay ratio; explicit action-unit recipe, observation settings, batches and optional reference-pose initialization",
        "torch_compile_disabled": os.environ.get("TORCH_COMPILE_DISABLE") == "1",
        "source_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                "timed.py",
                "env.py",
                "reference_init.py",
                "control.py",
                "runtime.lock",
            )
        },
        "motion_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    os.chdir(output)
    env = create_env(environment, args.num_envs, device)
    try:
        runner = SuperMimicRunner(
            env, config, task_id="SuperMimic-GenCoord-Spineback", device=device
        )
        elapsed = 0.0
        if args.bound_actions:
            bound_actor(runner.policy_learner.actor, env)
        if args.reference_init_steps:
            torch.cuda.synchronize()
            init_start = time.monotonic()
            initialization = initialize_actor(runner, args.reference_init_steps)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - init_start
            initialization["training_seconds"] = elapsed
            (output / "reference-initialization.json").write_text(
                json.dumps(initialization, indent=2) + "\n"
            )
            print("REFERENCE_INIT " + json.dumps(initialization), flush=True)
        env.reset()
        runner._seed_sim_history()
        ratio = Ratio(
            args.num_envs
            / config.wm.num_batches
            / config.wm.batch_size
            / config.wm.horizon
            * config.replay_ratio
        )
        step, updates = 0, 0
        checkpoint_index, last_log = 0, -30.0
        losses = {}
        progress = {}
        while checkpoint_index < len(budgets):
            torch.cuda.synchronize()
            cycle_start = time.monotonic()
            runner.step()
            if args.debug_finite:
                check_finite(runner, output, "collection", step)
            for _ in range(ratio(step)):
                if runner.replay_buffer.num_transitions < config.wm.horizon:
                    continue
                data = (
                    runner.replay_buffer.sample(config.wm.horizon, config.wm.batch_size)
                    for _ in range(config.wm.num_batches)
                )
                starts = (
                    sample_start(
                        runner.replay_buffer,
                        config.history_length,
                        config.policy.batch_size,
                    )
                    for _ in range(config.policy.num_batches)
                )
                losses.update(runner.world_model_learner.update(data))
                if args.debug_finite:
                    check_finite(runner, output, "world_model_update", step)
                losses.update(runner.policy_learner.update(starts))
                if args.debug_finite:
                    check_finite(runner, output, "policy_update", step)
                updates += 1
            torch.cuda.synchronize()
            elapsed += time.monotonic() - cycle_start
            step += 1
            if elapsed - last_log >= 30 or elapsed >= budgets[checkpoint_index] * 60:
                progress = {
                    "status": "training",
                    "training_seconds": elapsed,
                    "collection_steps": step,
                    "environment_transitions": step * args.num_envs,
                    "learner_updates": updates,
                    "real_transitions_per_second": step * args.num_envs / elapsed,
                    "losses": {k: float(v.detach().cpu()) for k, v in losses.items()},
                    "mean_recent_episode_steps": (
                        sum(runner.logger.lenbuffer) / len(runner.logger.lenbuffer)
                        if runner.logger.lenbuffer
                        else None
                    ),
                    "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
                if any(
                    not torch.isfinite(torch.tensor(v))
                    for v in progress["losses"].values()
                ):
                    (output / "failure.json").write_text(
                        json.dumps(progress, indent=2) + "\n"
                    )
                    raise RuntimeError("Nonfinite learner metrics; see training log")
                (output / "progress.json").write_text(
                    json.dumps(progress, indent=2) + "\n"
                )
                with (output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(progress) + "\n")
                print(json.dumps(progress), flush=True)
                last_log = elapsed
            while (
                checkpoint_index < len(budgets)
                and elapsed >= budgets[checkpoint_index] * 60
            ):
                budget = budgets[checkpoint_index]
                save_checkpoint(
                    runner,
                    output / f"minutes-{budget:06.3f}",
                    dict(
                        progress,
                        status="completed",
                        target_minutes=budget,
                        budget_overshoot_seconds=elapsed - budget * 60,
                    ),
                )
                checkpoint_index += 1
        (output / "result.json").write_text(
            json.dumps(dict(progress, status="completed"), indent=2) + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
