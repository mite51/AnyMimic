"""Score each fixed time checkpoint, render its replay and collect report evidence."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

CHARACTER = Path(__file__).resolve().parents[1]
ROOT = CHARACTER.parents[1]


def read(path):
    return json.loads(path.read_text())


def run_logged(command, log):
    with log.open("w") as stream:
        subprocess.run(
            command, cwd=CHARACTER, stdout=stream, stderr=subprocess.STDOUT, check=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--reuse-completed",
        action="store_true",
        help="Reuse scored and rendered files after checking their hashes",
    )
    parser.add_argument("--rerender-videos", action="store_true")
    args = parser.parse_args()
    source = args.run.resolve()
    config = read(source / "run.json")
    if config.get("recipe_version", "legacy") != "legacy":
        parser.error(
            "finish publishes the legacy time-budget study. For a revised recipe, use score and video with separate output paths to preserve the original results."
        )
    if read(source / "result.json")["status"] != "completed":
        raise RuntimeError("Training has not completed all fixed time budgets")
    media = ROOT / "docs/anymimic"
    report = CHARACTER / "reports/supermimic"
    report.mkdir(exist_ok=True)
    records = {}
    proto_python = os.environ.get(
        "PROTO_PYTHON",
        str(Path.home() / "anaconda3/envs/protomotion_isaaclab_12/bin/python"),
    )
    for minutes in config["budget_minutes"]:
        tag = f"minutes-{minutes:06.3f}"
        checkpoint = source / tag
        training = read(checkpoint / "result.json")
        assert training["all_parameters_finite"]
        for name, digest in training["checkpoint_sha256"].items():
            assert (
                hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() == digest
            )
        scored = source / "scores" / tag
        score_command = [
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
        ]
        if args.reuse_completed and (scored / "summary.json").exists():
            cached = read(scored / "summary.json")
            assert (
                cached["checkpoint_sha256"] == training["checkpoint_sha256"]["actor.pt"]
            )
            assert cached["horizon"] == "study"
        else:
            run_logged(score_command, source / f"score-{tag}.log")
        movie = media / f"supermimic-{minutes:06.3f}min.mp4"
        video_command = [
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
            f"SuperMimic {minutes:g} min",
        ]
        if (
            args.reuse_completed
            and not args.rerender_videos
            and movie.exists()
            and movie.with_suffix(".json").exists()
        ):
            cached = read(movie.with_suffix(".json"))
            assert (
                cached["video_sha256"] == hashlib.sha256(movie.read_bytes()).hexdigest()
            )
            for action, digest in cached["source_trace_sha256"].items():
                assert (
                    hashlib.sha256((scored / f"{action}.npz").read_bytes()).hexdigest()
                    == digest
                )
        else:
            run_logged(video_command, source / f"video-{tag}.log")
        scores = read(scored / "summary.json")
        actions = scores["actions"]
        records[str(minutes)] = {
            "training": training,
            "scores": scores,
            "aggregate": {
                "tracking_pass": sum(a["tracking_pass"] for a in actions.values()),
                "upright": sum(a["upright"] for a in actions.values()),
                "error_m": sum(
                    a["median_trial_mean_link_error_m"] for a in actions.values()
                )
                / 4,
                "jump_m": actions["jump"]["median_peak_all_paw_clearance_m"],
            },
            "video": movie.name,
            "video_manifest": read(movie.with_suffix(".json")),
        }
        print(f"{minutes:g} min: {records[str(minutes)]['aggregate']}", flush=True)
    final_minutes = max(config["budget_minutes"])
    final_tag = f"minutes-{final_minutes:06.3f}"
    portable = CHARACTER / "pretrained/supermimic-clean"
    portable.mkdir(exist_ok=True)
    for name in ("actor.pt", "world_model.pt", "result.json"):
        shutil.copy2(source / final_tag / name, portable / name)
    shutil.copy2(source / "run.json", portable / "run.json")
    motion_source = (
        Path(os.environ.get("SUPERMIMIC_WORKSPACE", ROOT / "runs/supermimic"))
        / "motions"
    )
    (portable / "motions").mkdir(exist_ok=True)
    for name in [*config["motion_files"], "manifest.json"]:
        shutil.copy2(
            motion_source / Path(name).name, portable / "motions" / Path(name).name
        )
    protocol = read(CHARACTER / "supermimic_adapter/time-budget-protocol.json")
    comparison = None
    baseline_files = [
        CHARACTER / f"reports/long-study/study-{name}-s0/1280/{action}.npz"
        for name in ("anymove-clean", "default-clean", "v5-clean")
        for action in ("walk", "run", "stalk", "jump")
    ]
    if all(p.exists() for p in baseline_files):
        comparison_movie = media / "all-controllers-comparison.mp4"
        run_logged(
            [
                proto_python,
                "-m",
                "supermimic_adapter.comparison_video",
                "--traces",
                str(source / "scores" / final_tag),
                "--motions",
                str(
                    Path(
                        os.environ.get("SUPERMIMIC_WORKSPACE", ROOT / "runs/supermimic")
                    )
                    / "motions"
                ),
                "--training-result",
                str(source / final_tag / "result.json"),
                "--output",
                str(comparison_movie),
            ],
            source / "comparison-video.log",
        )
        comparison = read(comparison_movie.with_suffix(".json"))
        run_logged(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                "3",
                "-i",
                str(comparison_movie),
                "-frames:v",
                "1",
                "-vf",
                "scale=1000:-2",
                "-q:v",
                "3",
                str(media / "all-controllers-comparison.jpg"),
            ],
            source / "comparison-poster.log",
        )
    training_log = source.with_suffix(".log")
    solver_warnings = (
        training_log.read_text().count("linesearch iterations limit reached")
        if training_log.exists()
        else None
    )
    evidence = {
        "protocol": protocol,
        "config": config,
        "checkpoints": records,
        "runtime": read(CHARACTER / "supermimic_adapter/runtime.lock"),
        "comparison_video": comparison,
        "validation": read(report / "pilot.json")["validation"],
        "solver_linesearch_limit_warnings": solver_warnings,
        "source_sha256": {
            name: hashlib.sha256(
                (CHARACTER / "supermimic_adapter" / name).read_bytes()
            ).hexdigest()
            for name in ("timed.py", "env.py", "score.py", "metrics.py", "video.py")
        },
        "comparison_eligible": False,
        "time_budget_matched": True,
        "included_in_original_24_run_study": False,
        "note": "Same reported elapsed training budgets; recipe and simulator differences prevent a controlled architecture-only comparison",
    }
    (report / "time-budget.json").write_text(json.dumps(evidence, indent=2) + "\n")
    shutil.copy2(source / "metrics.jsonl", report / "time-budget-metrics.jsonl")
    if training_log.exists():
        shutil.copy2(training_log, report / "time-budget-training.txt")
    # Use the existing authoring runtime for a static, exportable scientific plot.
    plot_script = CHARACTER / "supermimic_adapter/plot.py"
    run_logged(
        [
            proto_python,
            str(plot_script),
            "--metrics",
            str(source / "metrics.jsonl"),
            "--output",
            str(media / "supermimic-initial-learning.png"),
        ],
        source / "plot.log",
    )


if __name__ == "__main__":
    main()
