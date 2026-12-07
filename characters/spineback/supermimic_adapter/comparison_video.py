"""Render four controllers around a half-size reference without covering any panel."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

from supermimic_adapter.video import CHARACTER, panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--training-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supermimic-label", default="SuperMimic")
    args = parser.parse_args()
    training = json.loads(args.training_result.read_text())
    protocol = json.loads(
        (CHARACTER / "supermimic_adapter/time-budget-protocol.json").read_text()
    )
    proto_minutes = protocol["baselines"]["default-clean"]["seed0_minutes"]
    v5_minutes = protocol["baselines"]["v5-clean"]["seed0_minutes"]
    residual_minutes = protocol["baselines"]["anymove-clean"]["seed0_minutes"]
    labels = [
        "Authored reference",
        f"AnyMimic residual | {residual_minutes:.2f} min",
        f"ProtoMotions Mimic | {proto_minutes:.2f} min",
        f"Mini-Brain v5 | {v5_minutes:.2f} min",
        f"{args.supermimic_label} | {training['training_seconds'] / 60:.2f} min",
    ]
    model = mujoco.MjModel.from_xml_path(str(CHARACTER / "assets/spineback.xml"))
    data = mujoco.MjData(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1600x1060",
            "-r",
            "15",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.output),
        ],
        stdin=subprocess.PIPE,
    )
    frames, sources = 0, {}
    try:
        for name in ("walk", "run", "stalk", "jump"):
            paths = [
                CHARACTER
                / f"reports/long-study/study-anymove-clean-s0/1280/{name}.npz",
                CHARACTER
                / f"reports/long-study/study-default-clean-s0/1280/{name}.npz",
                CHARACTER / f"reports/long-study/study-v5-clean-s0/1280/{name}.npz",
                args.traces / f"{name}.npz",
            ]
            traces = []
            for i, path in enumerate(paths):
                sources[f"{name}/{i}"] = hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path) as t:
                    positions = t["pos"][:, 0].copy()
                    positions[:, :, :2] -= positions[0, 0, :2].copy()
                    traces.append(
                        {
                            "pos": positions,
                            "quat": (
                                t["rot"][:, 0].copy()
                                if i < 3
                                else t["quat_wxyz"][:, 0][..., [1, 2, 3, 0]].copy()
                            ),
                            "names": t["body_names"].tolist(),
                        }
                    )
            with np.load(args.motions / f"{name}.npz") as motion:
                reference_origin = motion["root_pos_w"][1, :2].copy()
                count = min(len(t["pos"]) for t in traces)
                for frame in range(0, count, 2):
                    stamp = (frame + 1) / 30
                    data.qpos[:] = np.r_[
                        motion["root_pos_w"][frame + 1],
                        motion["root_quat_w"][frame + 1],
                        motion["joint_pos"][frame + 1],
                    ]
                    mujoco.mj_forward(model, data)
                    reference_pos = data.xpos[1:].copy()
                    reference_pos[:, :2] -= reference_origin
                    names = [model.body(i).name for i in range(1, model.nbody)]
                    ids = [
                        names.index(model.body(int(b)).name) for b in model.geom_bodyid
                    ]
                    images = [
                        panel(
                            model,
                            ids,
                            reference_pos,
                            data.xquat[1:, [1, 2, 3, 0]],
                            labels[0],
                            stamp,
                        )
                    ]
                    for label, t in zip(labels[1:], traces, strict=True):
                        ids = [
                            t["names"].index(model.body(int(b)).name)
                            for b in model.geom_bodyid
                        ]
                        images.append(
                            panel(
                                model,
                                ids,
                                t["pos"][frame],
                                t["quat"][frame],
                                label,
                                stamp,
                            )
                        )
                    canvas = np.full((1060, 1600, 3), (24, 30, 30), dtype=np.uint8)
                    for image, (left, top) in zip(
                        images[1:],
                        [(0, 60), (960, 60), (0, 540), (960, 540)],
                        strict=True,
                    ):
                        canvas[top : top + 480, left : left + 640] = image
                    # A dedicated center column keeps the half-size reference off
                    # every controller, including its labels and feet.
                    canvas[420:660, 640:960] = cv2.resize(
                        images[0], (320, 240), interpolation=cv2.INTER_AREA
                    )
                    cv2.rectangle(canvas, (640, 420), (959, 659), (112, 145, 130), 1)
                    cv2.putText(
                        canvas,
                        "Reference | half size",
                        (655, 405),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (237, 242, 239),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        f"{name.upper()} | All four Spineback controllers | clean training | seed 0",
                        (20, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (237, 242, 239),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        "Measured collision geometry | trial 0 | real time | independent pelvis-following cameras",
                        (20, 1046),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (198, 212, 205),
                        1,
                        cv2.LINE_AA,
                    )
                    encoder.stdin.write(canvas.tobytes())
                    frames += 1
    finally:
        encoder.stdin.close()
        status = encoder.wait()
    if status:
        raise RuntimeError(f"Video encoder exited with {status}")
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "frames": frames,
                "file": args.output.name,
                "fps": 15,
                "trial": 0,
                "seed": 0,
                "panel_labels": labels,
                "layout": {
                    "canvas": [1600, 1060],
                    "controller_panel": [640, 480],
                    "reference_panel": [320, 240],
                    "reference_position": [640, 420],
                    "controller_positions": [[0, 60], [960, 60], [0, 540], [960, 540]],
                },
                "source_trace_sha256": sources,
                "video_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "note": f"Baselines are their existing seed-zero 1280-update checkpoints; SuperMimic uses the fixed {training['training_seconds'] / 60:g}-minute checkpoint. Panel labels show each run's actual training time, not the three-seed mean.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
