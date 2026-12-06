"""Score saved milestones, apply the registered extension rule, and publish the study."""

import json
import subprocess
import sys
import time
from pathlib import Path

from study.metrics import ACTIONS, analyze, summary
from study.train import CONDITIONS, OUT, name_for, train


def json_write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def evaluate(condition, seed, epochs, mask_at_inference=False):
    name = name_for(condition, seed)
    mode = ["mask-reflex"] if mask_at_inference else []
    out = OUT / (name + "-mask-at-inference" if mask_at_inference else name)
    out.mkdir(parents=True, exist_ok=True)
    missing = [
        str(e)
        for e in epochs
        if not all((out / str(e) / f"{a}.npz").exists() for a in ACTIONS)
    ]
    if missing:
        print(f"Evaluating {name} at {', '.join(missing)}", flush=True)
        log = out / ("eval-" + "-".join(missing) + ".log")
        for attempt in range(3):
            with log.open("a") as f:
                run = subprocess.run(
                    [
                        "timeout",
                        "--kill-after=15s",
                        "540s",
                        "study/evaluate",
                        name,
                        ",".join(missing),
                        *mode,
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            if run.returncode == 0:
                break
            print(
                f"Evaluation attempt {attempt + 1} exited {run.returncode}, {log}",
                flush=True,
            )
        else:
            raise RuntimeError(f"Evaluation failed: {log}")
    for epoch in epochs:
        d = out / str(epoch)
        scores = summary(analyze(d))
        json_write(d / "summary.json", scores)


def decision():
    detail = {}
    for condition in CONDITIONS:
        error_seeds = []
        balance_seeds = []
        for seed in (0, 1, 2):
            run = OUT / name_for(condition, seed)
            a, b = [
                json.loads((run / str(e) / "summary.json").read_text())
                for e in (320, 640)
            ]
            if b["error_m"] <= 0.9 * a["error_m"]:
                error_seeds.append(seed)
            if b["fixed_upright"] >= a["fixed_upright"] + 4:
                balance_seeds.append(seed)
        detail[condition] = dict(error_seeds=error_seeds, balance_seeds=balance_seeds)
    extend = any(len(v) >= 2 for row in detail.values() for v in row.values())
    result = dict(extend=extend, by_condition=detail)
    json_write(OUT / "decision.json", result)
    return extend


def main():
    from study.score_ready import refresh_report

    # The first 640-update run and following seeds use the already-launched matrix.
    # Wait for the atomic checkpoint and for the trainer to exit its last loop.
    end = Path("results", name_for(CONDITIONS[-1], 2), "epoch_640.ckpt")
    while not end.is_file():
        time.sleep(45)
    for seed in (0, 1, 2):
        for condition in CONDITIONS:
            evaluate(condition, seed, (160, 320, 640))
    extend = decision()
    refresh_report()
    if extend:
        for seed in (0, 1, 2):
            for condition in CONDITIONS:
                train(condition, seed, 1280)
                evaluate(condition, seed, (1280,))
                refresh_report()
    subprocess.run([sys.executable, "study/publish.py"], check=True)


if __name__ == "__main__":
    main()
