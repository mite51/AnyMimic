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
    "v5": "Mini-Brain v5 · live loads",
    "v5-off": "Mini-Brain v5 · masked loads",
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
                "condition": condition,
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
                    for key in (*KEYS, "clean_pass", "clean_upright")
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
                "condition": "supermimic-clean",
                "label": "SuperMimic · clean (1 seed)",
                "color": "#202020",
                "style": "--",
                "marker": "D",
                "seeds": 1,
                "minutes": [
                    r["training"]["training_seconds"] / 60 for r in checkpoints
                ],
                "metrics": {
                    "error_m": [r["aggregate"]["error_m"] for r in checkpoints],
                    "jump_m": [
                        r["aggregate"].get(
                            "jump_clearance_m", r["aggregate"].get("jump_m")
                        )
                        for r in checkpoints
                    ],
                    "clean_pass": [
                        r["aggregate"].get("tracking_pass", 0) for r in checkpoints
                    ],
                    "clean_upright": [r["aggregate"]["upright"] for r in checkpoints],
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
            "Paw clearance alone does not establish successful motion tracking.",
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
        ax.set_xlim(
            0,
            max(
                max(r["minutes"])
                for r in data["series"]
                if r["metrics"][key] is not None
            )
            * 1.04,
        )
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
        "SuperMimic needed additional training time to approach the motions; impact tests were not run.",
        fontsize=9,
    )
    fig.savefig(output, dpi=145)
    plt.close(fig)
    output.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


def render_clean(data, output):
    """Compare the four complete controllers on the same clean-tracking tests."""
    selected = [
        r
        for r in data["series"]
        if r.get("condition")
        in ("anymove-clean", "default-clean", "v5-clean", "supermimic-clean")
    ]
    labels = {
        "anymove-clean": "AnyMimic residual",
        "default-clean": "ProtoMotions Mimic",
        "v5-clean": "Mini-Brain v5",
        "supermimic-clean": "SuperMimic",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.77, bottom=0.21, wspace=0.21)
    for row in selected:
        label = labels[row["condition"]]
        for ax, key in zip(axes, ("error_m", "clean_pass"), strict=True):
            ax.plot(
                row["minutes"],
                row["metrics"][key],
                "o-",
                label=label,
                color=row["color"],
                linewidth=2,
                markersize=5,
            )
    axes[0].set(
        title="Motion tracking error · lower is better",
        ylabel="Equal-action median link error (m)",
        yscale="log",
    )
    axes[0].set_yticks([0.07, 0.1, 0.2, 0.5, 1, 2])
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[0].yaxis.set_minor_formatter(plt.NullFormatter())
    axes[1].set(
        title="Strict tracking passes · higher is better",
        ylabel="Trials / 64",
        ylim=(-1, 66),
    )
    for ax in axes:
        ax.set(xlabel="Elapsed training time (min)", xlim=(0, 185))
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        "How much training time does each controller need?", y=0.995, fontsize=15
    )
    fig.text(
        0.07,
        0.065,
        "PPO: mean of three training seeds. SuperMimic: one seed; additional training time to approach similar behavior.",
        fontsize=9,
    )
    fig.text(
        0.07,
        0.025,
        "Same four clean motions; complete recipes and simulators differ. SuperMimic still misses the running path.",
        fontsize=9,
    )
    fig.savefig(output, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", type=Path)
    parser.add_argument("--supermimic", type=Path)
    parser.add_argument(
        "--data", type=Path, help="Regenerate from the self-contained chart data"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean-output", type=Path)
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
    if args.clean_output:
        render_clean(data, args.clean_output)


if __name__ == "__main__":
    main()
