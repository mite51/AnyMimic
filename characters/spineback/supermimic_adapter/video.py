"""Make a reference-versus-pilot collision-rig reel from saved score traces."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

from comparison.collider_overlay import PROJECTION, composite

CHARACTER = Path(__file__).resolve().parents[1]


def panel(model, ids, pos, quat, label, stamp):
    width, height = 640, 480
    image = np.full((height, width, 3), (38, 43, 43), dtype=np.uint8)
    target = np.r_[pos[0, :2], 1.2]

    def project(points):
        return np.rint(
            (points - target) @ PROJECTION.T * width / 7.35 + [width / 2, height / 2]
        ).astype(np.int32)

    for axis in (0, 1):
        for offset in range(-12, 13):
            a = np.r_[target[:2] - 12, 0.0]
            b = np.r_[target[:2] + 12, 0.0]
            a[axis] = b[axis] = (np.floor(target[axis] / 0.8) + offset) * 0.8
            cv2.line(
                image,
                tuple(project(a)),
                tuple(project(b)),
                (67, 74, 73),
                1,
                cv2.LINE_AA,
            )
    composite(image, model, ids, pos, quat, target, [], [])
    cv2.rectangle(image, (0, 0), (width, 44), (24, 30, 30), -1)
    cv2.putText(
        image,
        label,
        (18, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (237, 242, 239),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"{stamp:.2f} s",
        (18, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (215, 224, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"Forward travel {-pos[0, 1]:.2f} m",
        (330, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (215, 224, 220),
        1,
        cv2.LINE_AA,
    )
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--training-result", type=Path, help="Checkpoint result.json for the caption"
    )
    parser.add_argument("--label", default="SuperMimic pilot")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    caption = "68 s training | 40,960 transitions"
    training = None
    if args.training_result:
        training = json.loads(args.training_result.read_text())
        caption = (
            f"{training['training_seconds'] / 60:.2f} min training | "
            f"{training['environment_transitions']:,} transitions"
        )
    model = mujoco.MjModel.from_xml_path(str(CHARACTER / "assets/spineback.xml"))
    data = mujoco.MjData(model)
    frames = 0
    inputs = {}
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
            "1280x580",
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
    try:
        for name in ("walk", "run", "stalk", "jump"):
            path = args.traces / f"{name}.npz"
            inputs[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with (
                np.load(path) as trace,
                np.load(args.motions / f"{name}.npz") as motion,
            ):
                names = trace["body_names"].tolist()
                ids = [names.index(model.body(int(b)).name) for b in model.geom_bodyid]
                assert float(trace["dt"]) == 1 / 30
                assert int(trace["starts_frames"][0]) == 0
                actual_origin = trace["pos"][0, 0, 0, :2].copy()
                reference_origin = motion["root_pos_w"][1, :2].copy()
                for frame in range(0, len(trace["pos"]), 2):
                    reference_frame = frame + 1
                    data.qpos[:] = np.r_[
                        motion["root_pos_w"][reference_frame],
                        motion["root_quat_w"][reference_frame],
                        motion["joint_pos"][reference_frame],
                    ]
                    mujoco.mj_forward(model, data)
                    reference = data.xpos[1:].copy()
                    assert (
                        np.max(np.abs(reference - trace["reference"][frame, 0])) < 2e-4
                    )
                    stamp = reference_frame / 30
                    reference[:, :2] -= reference_origin
                    actual_pos = trace["pos"][frame, 0].copy()
                    actual_pos[:, :2] -= actual_origin
                    left = panel(
                        model,
                        ids,
                        reference,
                        data.xquat[1:, [1, 2, 3, 0]],
                        "Authored reference",
                        stamp,
                    )
                    right = panel(
                        model,
                        ids,
                        actual_pos,
                        trace["quat_wxyz"][frame, 0][:, [1, 2, 3, 0]],
                        f"{args.label} | measured physics",
                        stamp,
                    )
                    canvas = np.full((580, 1280, 3), (24, 30, 30), dtype=np.uint8)
                    canvas[60:540] = np.hstack([left, right])
                    cv2.putText(
                        canvas,
                        f"{name.upper()}   |   SuperMimic collision-rig replay",
                        (20, 38),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (237, 242, 239),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        canvas,
                        caption + " | trial 0 | real time | cameras follow pelvis",
                        (20, 565),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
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
    manifest = {
        "frames": frames,
        "fps": 15,
        "trial": 0,
        "source_trace_sha256": inputs,
        "video_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "note": "Authored and simulated collision geometry; no sphere impacts; cameras follow each pelvis; display XY origins are rebased to the first recorded pelvis position",
        "label": args.label,
        "training": training,
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
