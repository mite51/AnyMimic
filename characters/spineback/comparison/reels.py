"""Render synchronized comparison panels from measured Isaac Lab body and sphere poses."""

import fcntl
from pathlib import Path
import subprocess

import cv2
import mujoco
import numpy as np
from collider_overlay import composite

BASE = Path("reports/comparison")
NAMES = ["default-clean", "default-drops", "v5-clean", "v5-drops"]
ACTIONS = ["walk", "run", "stalk", "jump"]
LABELS = [
    "Mimic  /  clean training",
    "Mimic  /  drop training",
    "Mini-Brain v5  /  clean training",
    "Mini-Brain v5  /  drop training",
]


def make_clips():
    for name in NAMES:
        for test in ["impacts", "clean"]:
            for action in ACTIONS:
                folder = BASE / name / test
                output = folder / (action + ".mp4")
                pending = output.with_suffix(".part.mp4")
                if (
                    output.exists()
                    and output.stat().st_mtime_ns
                    >= (folder / (action + ".npz")).stat().st_mtime_ns
                ):
                    continue
                with (folder / (action + ".render.log")).open("w") as log:
                    subprocess.run(
                        [
                            "./run",
                            "render",
                            str(folder / (action + ".npz")),
                            str(pending),
                            "--stride",
                            "2",
                            "--trial",
                            "0",
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                pending.replace(output)


def reel(test):
    model = mujoco.MjModel.from_xml_path("assets/spineback.xml")
    output = BASE / f"spineback-{test}.mp4"
    if output.exists() and all(
        output.stat().st_mtime_ns
        >= (BASE / name / test / f"{action}.mp4").stat().st_mtime_ns
        for name in NAMES
        for action in ACTIONS
    ):
        return
    pending = output.with_suffix(".part.mp4")
    width, height = 600, 400
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-s",
        "1200x886",
        "-r",
        "15",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(pending),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as movie:
        for action in ACTIONS:
            videos, traces = [], []
            for name in NAMES:
                folder = BASE / name / test
                video = cv2.VideoCapture(str(folder / (action + ".mp4")))
                assert video.isOpened()
                videos.append(video)
                with np.load(folder / (action + ".npz")) as tr:
                    names = list(tr["body_names"])
                    ids = [
                        names.index(model.body(int(b)).name) for b in model.geom_bodyid
                    ]
                    pos = tr["pos"][::2, 0].copy()
                    origin = pos[0, 0, :2].copy()
                    pos[:, :, :2] -= origin
                    sphere = (
                        tr["spheres"][::2, :, :3].copy() if test == "impacts" else None
                    )
                    if sphere is not None:
                        sphere[:, :, :2] -= origin
                    traces.append(
                        (
                            pos,
                            tr["rot"][::2, 0],
                            ids,
                            sphere,
                            tr["drops"] if sphere is not None else [],
                            tr["radii"] if sphere is not None else [],
                        )
                    )
            n = len(traces[0][0])
            assert all(int(v.get(cv2.CAP_PROP_FRAME_COUNT)) == n for v in videos)
            for f in range(n):
                canvas = np.full((886, 1200, 3), (37, 30, 23), dtype=np.uint8)
                condition = (
                    "1,250 kg vertical drops"
                    if test == "impacts"
                    else "Unperturbed simulation"
                )
                cv2.putText(
                    canvas,
                    f"{action.upper()}    |    {condition}    |    {f / 15:.1f} s",
                    (17, 32),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.82,
                    (244, 243, 237),
                    1,
                    cv2.LINE_AA,
                )
                for i, (video, data) in enumerate(zip(videos, traces)):
                    ok, frame = video.read()
                    assert ok
                    pos, rot, ids, spheres, drops, radii = data
                    if spheres is not None:
                        xy = pos[max(0, f - 5) : f + 6, 0, :2].mean(0)
                        target = np.array([xy[0], xy[1] + 0.12, 2.02])
                        slots = np.where(drops <= 2 * f)[0]
                        composite(
                            frame,
                            model,
                            ids,
                            pos[f],
                            rot[f],
                            target,
                            spheres[f, slots],
                            radii[slots],
                        )
                    x = (i % 2) * width
                    y = 44 + (i // 2) * (height + 21)
                    canvas[y : y + height, x : x + width] = cv2.resize(
                        frame, (width, height), interpolation=cv2.INTER_AREA
                    )
                    cv2.putText(
                        canvas,
                        LABELS[i],
                        (x + 10, y + height + 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.53,
                        (236, 238, 221),
                        1,
                        cv2.LINE_AA,
                    )
                movie.stdin.write(canvas.tobytes())
            for v in videos:
                v.release()
        movie.stdin.close()
        if movie.wait():
            raise RuntimeError("FFmpeg comparison encode failed")
    pending.replace(output)


if __name__ == "__main__":
    with (BASE / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        make_clips()
        for condition in ["impacts", "clean"]:
            reel(condition)
