"""Compare PPO and SuperMimic checkpoints on the same elapsed-time axis."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

KEYS = ("error_m", "fixed_upright", "heldout_upright", "jump_m")
LABELS = {
    "anymove": "AnyMimic residual",
    "default": "ProtoMotions Mimic",
    "v5": "v5 · live loads",
    "v5-off": "v5 · masked loads",
}
COLORS = dict(zip(LABELS, ("#17685a", "#c48a12", "#3268a5", "#a14673")))


def indexed(mapping, key):
    return mapping[key] if key in mapping else mapping[str(key)]


def chart_data(results, epochs, supermimic):
    series = []
    for condition, seeds in results.items():
        model, regime = condition.rsplit("-", 1)
        values = [
            [indexed(indexed(seeds, seed), epoch) for seed in (0, 1, 2)]
            for epoch in epochs
        ]
        series.append(
            {
                "label": LABELS[model] + " · " + regime,
                "color": COLORS[model],
                "style": "-" if regime == "drops" else "--",
                "marker": "o",
                "seeds": 3,
                "minutes": [
                    float(np.mean([r["learner_minutes"] for r in rows]))
                    for rows in values
                ],
                "metrics": {
                    key: [float(np.mean([r[key] for r in rows])) for rows in values]
                    for key in KEYS
                },
            }
        )
    if supermimic:
        checkpoints = sorted(
            supermimic["checkpoints"].values(),
            key=lambda r: r["training"]["training_seconds"],
        )
        series.append(
            {
                "label": "SuperMimic port · clean (1 seed)",
                "color": "#202020",
                "style": "--",
                "marker": "D",
                "seeds": 1,
                "minutes": [
                    r["training"]["training_seconds"] / 60 for r in checkpoints
                ],
                "metrics": {
                    "error_m": [r["aggregate"]["error_m"] for r in checkpoints],
                    "jump_m": [r["aggregate"]["jump_m"] for r in checkpoints],
                    "fixed_upright": None,
                    "heldout_upright": None,
                },
            }
        )
    return {
        "x_unit": "elapsed training minutes",
        "ppo_epochs": list(epochs),
        "series": series,
        "notes": [
            "PPO points average three training seeds; SuperMimic uses one training seed.",
            "No SuperMimic fixed-drop or novel-drop tests were performed.",
            "Early SuperMimic clearance includes uncontrolled launches; it is not a successful tracked jump.",
            "Simulator and training recipes differ; this is an elapsed-time comparison.",
        ],
    }


def render(data, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(
        left=0.07, right=0.985, bottom=0.12, top=0.81, hspace=0.36, wspace=0.14
    )
    titles = (
        "Clean mean link error (m) · log scale",
        "Upright under fixed drops / 64",
        "Upright under novel drops / 64",
        "Unperturbed all-paw clearance (m)",
    )
    for ax, key, title in zip(axes.flat, KEYS, titles, strict=True):
        for row in data["series"]:
            if row["metrics"][key] is None:
                continue
            ax.plot(
                row["minutes"],
                row["metrics"][key],
                label=row["label"],
                color=row["color"],
                linestyle=row["style"],
                marker=row["marker"],
                linewidth=2.2 if row["seeds"] == 1 else 1.5,
                markersize=5,
            )
        ax.set(title=title, xlabel="Elapsed training time (min)")
        ax.set_xlim(0, max(max(r["minutes"]) for r in data["series"]) + 1.5)
        ax.grid(axis="y", alpha=0.2)
        if key in ("fixed_upright", "heldout_upright"):
            ax.set(ylim=(0, 67), yticks=[0, 16, 32, 48, 64])
            if any(r["metrics"][key] is None for r in data["series"]):
                ax.text(
                    0.97,
                    0.06,
                    "SuperMimic: not evaluated",
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=9,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "#b8b8b8",
                        "alpha": 0.95,
                        "pad": 4,
                    },
                )
        if key == "error_m":
            ax.set_yscale("log")
            ax.set_yticks([0.07, 0.1, 0.2, 0.5, 1, 2, 5])
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.965),
        ncol=3,
        fontsize=8.2,
    )
    fig.suptitle(
        "Spineback · training-time comparison including SuperMimic",
        y=0.995,
        fontsize=14,
    )
    fig.text(
        0.07,
        0.052,
        "Dashed: clean training · solid: drop training. PPO: mean of 3 seeds; SuperMimic: seed 0.",
        fontsize=9,
    )
    fig.text(
        0.07,
        0.026,
        "SuperMimic drop tests were not run. Its early paw clearance includes uncontrolled launches; see tracking error.",
        fontsize=9,
    )
    fig.savefig(output, dpi=145)
    plt.close(fig)
    output.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path)
    parser.add_argument("--supermimic", type=Path)
    parser.add_argument(
        "--data", type=Path, help="Regenerate from the self-contained chart data"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.data:
        data = json.loads(args.data.read_text())
    elif args.baselines:
        data = chart_data(
            json.loads(args.baselines.read_text()),
            (160, 320, 640, 1280),
            json.loads(args.supermimic.read_text()) if args.supermimic else None,
        )
    else:
        parser.error("Supply --data or --baselines")
    render(data, args.output)


if __name__ == "__main__":
    main()
