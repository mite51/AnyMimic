"""Evaluate fixed V2 checkpoints without replacing the original SuperMimic study.

Run with the ProtoMotions authoring Python after the timed job completes. Actor
replay uses the isolated SuperMimic runtime; rendering and plots use this Python.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from supermimic_adapter.finish import CHARACTER, ROOT, read, run_logged


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(scores):
    actions = scores["actions"].values()
    return {
        "tracking_pass": sum(a["tracking_pass"] for a in actions),
        "upright": sum(a["upright"] for a in actions),
        "trials": sum(a["trials"] for a in actions),
        "error_m": sum(a["median_trial_mean_link_error_m"] for a in actions) / 4,
        "jump_clearance_m": scores["actions"]["jump"][
            "median_peak_all_paw_clearance_m"
        ],
    }


def run_diagnostic(trace_path):
    """Separate translation lag from pelvis-relative pose error without yaw alignment."""
    import numpy as np

    with np.load(trace_path) as trace:
        pos, ref = trace["pos"], trace["reference"]
    root_error = np.linalg.norm(pos[:, :, 0] - ref[:, :, 0], axis=-1)
    relative_error = np.linalg.norm(
        (pos - pos[:, :, :1]) - (ref - ref[:, :, :1]), axis=-1
    )
    ref_distance = ref[0, :, 0, 1] - ref[-1, :, 0, 1]
    actual_distance = pos[0, :, 0, 1] - pos[-1, :, 0, 1]
    return {
        "motion": "run",
        "protocol": "Same 16 final-checkpoint trials, no yaw alignment. Each pelvis is subtracted only for the relative-pose diagnostic; strict scores remain in world space.",
        "median_trial_mean_pelvis_error_m": float(np.median(root_error.mean(0))),
        "median_final_pelvis_error_m": float(np.median(root_error[-1])),
        "median_trial_mean_pelvis_relative_link_error_m": float(
            np.median(relative_error.mean((0, 2)))
        ),
        "median_reference_forward_distance_m": float(np.median(ref_distance)),
        "median_actual_forward_distance_m": float(np.median(actual_distance)),
        "median_forward_distance_deficit_m": float(
            np.median(ref_distance - actual_distance)
        ),
    }


def plot(records, metrics, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(records.values())
    minutes = [r["training"]["training_seconds"] / 60 for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    axes[0].plot(
        minutes, [r["aggregate"]["error_m"] for r in rows], "o-", color="#a34c70"
    )
    axes[0].set(
        title="Measured tracking error", ylabel="Equal-action median link error (m)"
    )
    axes[1].plot(
        minutes,
        [r["aggregate"]["tracking_pass"] for r in rows],
        "o-",
        label="Strict tracking",
        color="#276bb1",
    )
    axes[1].plot(
        minutes,
        [r["aggregate"]["upright"] for r in rows],
        "o--",
        label="Finished upright",
        color="#177c69",
    )
    axes[1].set(title="64 measured rollouts", ylabel="Trials", ylim=(-1, 65))
    axes[1].legend()
    training = [
        json.loads(line) for line in metrics.read_text().splitlines() if line.strip()
    ]
    training = [r for r in training if "Loss/state" in r["losses"]]
    axes[2].plot(
        [r["training_seconds"] / 60 for r in training],
        [r["losses"]["Loss/state"] for r in training],
        color="#ad7136",
    )
    axes[2].set(
        title="Learned dynamics training loss", ylabel="Training loss", yscale="log"
    )
    for ax in axes:
        ax.set_xlabel("Elapsed training time (min)")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SuperMimic · additional training time · Spineback · seed 0")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--reuse-completed", action="store_true")
    args = parser.parse_args()
    source = args.run.resolve()
    config = read(source / "run.json")
    if config.get("recipe_version") != "spineback-v2" or not config.get(
        "bounded_actions"
    ):
        parser.error("Expected the prepared bounded-action V2 experiment")
    if (
        not (source / "result.json").exists()
        or read(source / "result.json")["status"] != "completed"
    ):
        parser.error("Training has not completed all fixed budgets")
    if max(config["budget_minutes"]) != 180:
        parser.error("This publisher expects the complete three-hour test")
    for name, expected in config["source_sha256"].items():
        if digest(CHARACTER / "supermimic_adapter" / name) != expected:
            raise RuntimeError(f"Training source changed since launch: {name}")
    asset_manifest = source / "input-assets/manifest.json"
    if asset_manifest.exists():
        for name, expected in read(asset_manifest).items():
            if digest(CHARACTER / "assets" / name) != expected:
                raise RuntimeError(f"Physical asset changed since launch: {name}")
    report = CHARACTER / "reports/supermimic"
    media = ROOT / "docs/anymimic"
    report.mkdir(exist_ok=True)
    records = {}
    for minutes in config["budget_minutes"]:
        tag = f"minutes-{minutes:06.3f}"
        checkpoint = source / tag
        training = read(checkpoint / "result.json")
        assert training["all_parameters_finite"]
        for name, expected in training["checkpoint_sha256"].items():
            assert digest(checkpoint / name) == expected, (tag, name)
        scored = source / "scores" / tag
        if args.reuse_completed and (scored / "summary.json").exists():
            scores = read(scored / "summary.json")
        else:
            run_logged(
                [
                    "./run",
                    "supermimic",
                    "score",
                    "--run",
                    str(source),
                    "--checkpoint",
                    str(checkpoint),
                    "--horizon",
                    "study",
                    "--output",
                    str(scored),
                ],
                source / f"score-{tag}.log",
            )
            scores = read(scored / "summary.json")
        assert scores["checkpoint_sha256"] == training["checkpoint_sha256"]["actor.pt"]
        assert (
            scores["world_model_sha256"]
            == training["checkpoint_sha256"]["world_model.pt"]
        )
        assert scores["bounded_actions"] and scores["reset_observations_refreshed"]
        assert scores["physics_hz"] == 240 and scores["horizon"] == "study"
        assert sum(a["trials"] for a in scores["actions"].values()) == 64
        assert all(
            a["max_commanded_joint_limit_violation_rad"] < 1e-5
            for a in scores["actions"].values()
        )
        movie = media / f"supermimic-v2-{minutes:06.3f}min.mp4"
        cached = (
            args.reuse_completed
            and movie.with_suffix(".json").exists()
            and read(movie.with_suffix(".json")).get("label") == "SuperMimic"
        )
        if cached:
            manifest = read(movie.with_suffix(".json"))
            assert digest(movie) == manifest["video_sha256"]
            assert all(
                digest(scored / f"{name}.npz") == value
                for name, value in manifest["source_trace_sha256"].items()
            )
        else:
            run_logged(
                [
                    "./run",
                    "supermimic",
                    "video",
                    "--traces",
                    str(scored),
                    "--output",
                    str(movie),
                    "--training-result",
                    str(checkpoint / "result.json"),
                    "--label",
                    "SuperMimic",
                ],
                source / f"video-{tag}.log",
            )
            manifest = read(movie.with_suffix(".json"))
        filename = f"three-hour-{minutes:06.3f}-score.json"
        shutil.copy2(scored / "summary.json", report / filename)
        records[str(minutes)] = {
            "training": training,
            "scores": scores,
            "aggregate": aggregate(scores),
            "score_file": filename,
            "video": movie.name,
            "video_manifest": manifest,
        }
        print(f"{minutes:g} min: {records[str(minutes)]['aggregate']}", flush=True)
    final_tag = f"minutes-{max(config['budget_minutes']):06.3f}"
    run_logged(
        [
            "./run",
            "supermimic",
            "audit",
            "--run",
            str(source),
            "--checkpoint",
            str(source / final_tag),
            "--output",
            str(source / "final-audit.json"),
        ],
        source / "final-audit.log",
    )
    shutil.copy2(source / "final-audit.json", report / "three-hour-audit.json")
    diagnostic = run_diagnostic(source / "scores" / final_tag / "run.npz")
    (report / "three-hour-run-diagnostic.json").write_text(
        json.dumps(diagnostic, indent=2, allow_nan=False) + "\n"
    )
    portable = CHARACTER / "pretrained/supermimic-v2"
    portable.mkdir(parents=True, exist_ok=True)
    for name in ("actor.pt", "world_model.pt", "result.json"):
        shutil.copy2(source / final_tag / name, portable / name)
    shutil.copy2(source / "run.json", portable / "run.json")
    (portable / "motions").mkdir(exist_ok=True)
    motions = source.parent / "motions"
    for name in (*config["motion_files"], "manifest.json"):
        shutil.copy2(motions / Path(name).name, portable / "motions" / Path(name).name)
    portable_score = source / "portable-score"
    run_logged(
        [
            "./run",
            "supermimic",
            "score",
            "--run",
            str(portable),
            "--checkpoint",
            str(portable),
            "--motions",
            str(portable / "motions"),
            "--horizon",
            "study",
            "--output",
            str(portable_score),
        ],
        source / "portable-score.log",
    )
    replay = read(portable_score / "summary.json")
    assert replay["checkpoint_sha256"] == digest(portable / "actor.pt")
    assert replay["world_model_sha256"] == digest(portable / "world_model.pt")
    shutil.copy2(
        portable_score / "summary.json", report / "three-hour-portable-check.json"
    )
    comparison = media / "supermimic-v2-180min-comparison.mp4"
    run_logged(
        [
            sys.executable,
            "-m",
            "supermimic_adapter.comparison_video",
            "--traces",
            str(source / "scores" / final_tag),
            "--motions",
            str(motions),
            "--training-result",
            str(source / final_tag / "result.json"),
            "--supermimic-label",
            "SuperMimic",
            "--output",
            str(comparison),
        ],
        source / "comparison-video.log",
    )
    log = source.with_suffix(".log").read_text()
    evidence = {
        "config": config,
        "checkpoints": records,
        "audit": read(source / "final-audit.json"),
        "running_diagnostic": diagnostic,
        "portable_replay": {
            "aggregate": aggregate(replay),
            "score_file": "three-hour-portable-check.json",
            "note": "Independent reload of packaged weights and bundled clips; GPU physics need not reproduce the first panel bit for bit",
        },
        "comparison_video": read(comparison.with_suffix(".json")),
        "solver_warnings": log.count("solver iterations limit reached"),
        "line_search_warnings": log.count("linesearch iterations limit reached"),
        "included_in_original_24_run_study": False,
        "note": "Single revised creature-port training seed; fixed checkpoints; final baselines in the comparison video retain their original shorter training times",
    }
    (report / "three-hour.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    shutil.copy2(source / "metrics.jsonl", report / "three-hour-metrics.jsonl")
    shutil.copy2(source.with_suffix(".log"), report / "three-hour-training.txt")
    plot(records, source / "metrics.jsonl", media / "supermimic-v2-training.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            "3",
            "-i",
            str(comparison),
            "-frames:v",
            "1",
            "-vf",
            "scale=1000:-2",
            str(comparison.with_suffix(".jpg")),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
