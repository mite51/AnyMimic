"""Evaluate completed 640-update runs while the next seed trains."""

import json
import subprocess
import sys
import time
from pathlib import Path

from study.finish import evaluate
from study.publish import label, table
from study.train import CONDITIONS, OUT, name_for


def refresh_report():
    rows = []
    extension = []
    for seed in (0, 1, 2):
        for condition in CONDITIONS:
            folder = OUT / name_for(condition, seed)
            if not (folder / "640/summary.json").is_file():
                continue
            scores = [
                json.loads((folder / str(e) / "summary.json").read_text())
                for e in (160, 320, 640)
            ]
            rows.append(
                [
                    label(condition),
                    seed,
                    *(f"{entry['error_m']:.3f}" for entry in scores),
                    *(entry["fixed_upright"] for entry in scores),
                    scores[-1]["heldout_upright"],
                ]
            )
            extended = folder / "1280/summary.json"
            if extended.exists():
                score = json.loads(extended.read_text())
                extension.append(
                    [
                        label(condition),
                        seed,
                        f"{score['error_m']:.3f}",
                        score["fixed_upright"],
                        score["heldout_upright"],
                        f"{score['jump_m']:.2f}",
                    ]
                )
    decision_path = OUT / "decision.json"
    decision = json.loads(decision_path.read_text()) if decision_path.exists() else None
    if decision and decision["extend"]:
        design = f"The three-seed improvement rule triggered an extension of all eight conditions. {len(extension)} of 24 runs have completed the 1,280-update evaluation."
    elif decision:
        design = "The registered improvement rule set the endpoint at 640 updates."
    else:
        design = "The extension decision will use all three seeds."
    section = f"<p>{len(rows)} of 24 training runs have completed the initial 640-update evaluation. Each row tracks one seed on the same four motions. {design} Held-out scores are reported separately from that decision.</p>"
    section += table(
        [
            "Training recipe",
            "Seed",
            "Error at 160 (m)",
            "At 320",
            "At 640",
            "Fixed upright at 160 / 64",
            "At 320",
            "At 640",
            "Held-out upright at 640 / 64",
        ],
        rows,
    )
    if extension:
        section += "<h3>Completed 1,280-update evaluations</h3>"
        section += table(
            [
                "Training recipe",
                "Seed",
                "Clean error (m)",
                "Fixed upright / 64",
                "Held-out upright / 64",
                "Jump (m)",
            ],
            extension,
        )
    path = OUT / "results.html"
    temp = path.with_suffix(".partial")
    temp.write_text(section)
    temp.replace(path)
    subprocess.run([sys.executable, "comparison/report.py"], check=True)


def main():
    # The final coordinator handles the last run and publishes the combined result.
    for seed in (0, 1, 2):
        for condition in CONDITIONS:
            if (condition, seed) == (CONDITIONS[-1], 2):
                return
            name = name_for(condition, seed)
            while not (
                Path("results", name, "epoch_640.ckpt").is_file()
                and (OUT / name / "segments.jsonl").is_file()
                and any(
                    json.loads(line)["end"] == 640
                    for line in (OUT / name / "segments.jsonl").read_text().splitlines()
                )
            ):
                time.sleep(30)
            evaluate(condition, seed, (160, 320, 640))
            refresh_report()


if __name__ == "__main__":
    main()
