"""Time-budgeted driver around the pinned official SuperMimic learners.

The collection/replay/update order follows SuperMimicRunner.run (Apache-2.0,
HybridRobotics SuperMimic, revision recorded in runtime.lock). Timing and local
checkpoint handling are specific to the AnyMimic comparison.
"""

import argparse
import hashlib
import json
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


def save_checkpoint(runner, output, progress):
    output.mkdir(parents=True, exist_ok=True)
    actor = runner.policy_learner.actor
    dynamics = runner.world_model_learner.dynamics
    finite = all(
        torch.isfinite(p).all().item()
        for module in (actor, dynamics)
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
    args = parser.parse_args()
    budgets = sorted(set(args.budget_minutes))
    if not budgets or any(b <= 0 for b in budgets):
        parser.error("Budgets must be positive")
    if min(args.num_envs, args.wm_batch, args.policy_batch) < 1:
        parser.error("Environment and batch counts must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run.json").exists():
        parser.error("Output already has a run.json; choose a fresh output directory")
    files = [
        args.motions.resolve() / f"{a}.npz" for a in ("walk", "run", "stalk", "jump")
    ]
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
    config.wm.batch_size = args.wm_batch
    config.policy.batch_size = args.policy_batch
    environment = env_cfg(files)
    environment.seed = args.seed
    environment.commands["motion"].sampling_mode = "external"
    record = {
        "seed": args.seed,
        "num_envs": args.num_envs,
        "smoke": False,
        "runner": asdict(config),
        "motion_files": [p.name for p in files],
        "budget_minutes": budgets,
        "comparison_eligible": False,
        "timing_scope": "Synchronized collection and learner cycles; excludes environment/model setup, checkpoint I/O and evaluation; includes learner warm-up and CUDA graph capture",
        "recipe": "Upstream network widths, horizons, return sampler and replay ratio; memory-adjusted batches",
        "torch_compile_disabled": os.environ.get("TORCH_COMPILE_DISABLE") == "1",
    }
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    os.chdir(output)
    env = create_env(environment, args.num_envs, device)
    try:
        runner = SuperMimicRunner(
            env, config, task_id="SuperMimic-GenCoord-Spineback", device=device
        )
        env.reset()
        runner._seed_sim_history()
        ratio = Ratio(
            args.num_envs
            / config.wm.num_batches
            / config.wm.batch_size
            / config.wm.horizon
            * config.replay_ratio
        )
        elapsed, step, updates = 0.0, 0, 0
        checkpoint_index, last_log = 0, -30.0
        losses = {}
        progress = {}
        while checkpoint_index < len(budgets):
            torch.cuda.synchronize()
            cycle_start = time.monotonic()
            runner.step()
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
                losses.update(runner.policy_learner.update(starts))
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
