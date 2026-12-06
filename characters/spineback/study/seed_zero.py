"""Give seed-zero load-masked controls the same 160-update restart as their live-load pair."""

from study.train import train

for condition in ("v5-off-clean", "v5-off-drops"):
    train(condition, 0, 160)
