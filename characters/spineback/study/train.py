"""Run the preregistered Spineback experiment matrix from the character directory."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

CONDITIONS = (
    "anymove-clean",
    "anymove-drops",
    "default-clean",
    "default-drops",
    "v5-clean",
    "v5-drops",
    "v5-off-clean",
    "v5-off-drops",
)
OUT = Path("reports/long-study")
LEGACY = {
    "anymove-clean": "spineback",
    **{k: k for k in ("default-clean", "default-drops", "v5-clean", "v5-drops")},
}
EXPERIMENT = {
    "anymove-clean": "quadruped/experiment.py",
    "anymove-drops": "study/anymove_drops.py",
    "default-clean": "comparison/default.py",
    "default-drops": "comparison/default_drops.py",
    "v5-clean": "comparison/v5.py",
    "v5-drops": "comparison/v5_drops.py",
    "v5-off-clean": "study/masked.py",
    "v5-off-drops": "study/masked_drops.py",
}


def name_for(condition, seed):
    return f"study-{condition}-s{seed}"


def state_epoch(file):
    if not file.exists():
        return 0
    state = torch.load(file, map_location="cpu", weights_only=False)
    assert state["step_count"] == state["epoch"] * 32768
    return state["epoch"]


def initialize(condition, seed, root):
    if seed or condition not in LEGACY or (root / "last.ckpt").exists():
        return
    source = Path("results", LEGACY[condition])
    root.mkdir(exist_ok=True)
    for file in source.iterdir():
        if file.is_file() and file.name != "last.ckpt":
            shutil.copy2(file, root / file.name)
    cfg = json.loads((root / "config.yaml").read_text())
    cfg["experiment_name"] = root.name
    (root / "config.yaml").write_text(json.dumps(cfg, indent=2))
    store = root / "resolved_configs.pt"
    configs = torch.load(store, weights_only=False, map_location="cpu")
    configs["agent"].save_epoch_checkpoint_every = 160
    torch.save(configs, store)
    assert state_epoch(source / "last.ckpt") == 160
    shutil.copy2(source / "last.ckpt", root / "epoch_160.ckpt")
    shutil.copy2(root / "epoch_160.ckpt", root / "last.ckpt")


def run_training(command, log):
    """Retry Kit startup stalls before the simulator starts collecting samples."""
    for attempt in range(3):
        with log.open("ab") as stream:
            start = stream.tell()
            with subprocess.Popen(
                command, stdout=stream, stderr=subprocess.STDOUT
            ) as child:
                while True:
                    try:
                        code = child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        stat = log.stat()
                        if stat.st_size == start or time.time() - stat.st_mtime < 180:
                            continue
                        with log.open("rb") as reader:
                            reader.seek(max(start, stat.st_size - 4096))
                            lines = reader.read().splitlines()
                        if not lines or b"Loading experience file:" not in lines[-1]:
                            continue
                        print(
                            f"Kit startup stalled on attempt {attempt + 1}. Retrying the saved training state.",
                            flush=True,
                        )
                        child.terminate()
                        try:
                            child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        break
                    if code:
                        raise subprocess.CalledProcessError(code, command)
                    return
    raise RuntimeError(f"Kit stalled on three launches. See {log}.")


def train(condition, seed, target):
    name = name_for(condition, seed)
    root = Path("results", name)
    initialize(condition, seed, root)
    completed = state_epoch(root / "last.ckpt")
    if completed >= target:
        return
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    command = [
        "./run",
        "train",
        "--experiment-name",
        name,
        "--experiment-path",
        EXPERIMENT[condition],
        "--seed",
        str(seed),
        "--training-max-iterations",
        str(target),
    ]
    if completed == 0:
        command += ["--overrides", "agent.save_epoch_checkpoint_every=160"]
    log = folder / f"train-{target}.log"
    start = time.time()
    print(f"{name} {completed} -> {target}", flush=True)
    run_training(command, log)
    assert state_epoch(root / "last.ckpt") == target
    assert (root / f"epoch_{target}.ckpt").exists()
    with (folder / "segments.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(start=completed, end=target, wall_seconds=time.time() - start)
            )
            + "\n"
        )


if __name__ == "__main__":
    target = int(sys.argv[1])
    for seed in (0, 1, 2):
        for condition in CONDITIONS:
            if seed == 0 and condition.startswith("v5-off-") and target > 160:
                train(condition, seed, 160)
            train(condition, seed, target)
