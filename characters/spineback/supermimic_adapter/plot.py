"""Plot real episode duration and world-model training loss against elapsed time."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.metrics) as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    rows = [
        r for r in rows if r["losses"] and r["mean_recent_episode_steps"] is not None
    ]
    x = [r["training_seconds"] / 60 for r in rows]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    axes[0].plot(
        x, [r["mean_recent_episode_steps"] / 30 for r in rows], color="#28746b"
    )
    axes[0].set(ylabel="Recent mean episode duration (s)", title="Real simulation")
    axes[1].plot(x, [r["losses"]["Loss/state"] for r in rows], color="#ad6135")
    axes[1].set(
        yscale="log", ylabel="World-model training loss", title="Learned dynamics"
    )
    for ax in axes:
        ax.set_xlabel("Elapsed training time (min)")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SuperMimic · full-size model · Spineback · seed 0")
    fig.savefig(args.output, dpi=170)


if __name__ == "__main__":
    main()
