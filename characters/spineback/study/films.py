"""Render final seed-zero, phase-zero trials and mark measured sphere contacts."""

import json
import itertools
import subprocess

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from study.train import OUT, name_for
from study.metrics import ACTIONS

NAMES = (
    "anymove-clean",
    "anymove-drops",
    "default-clean",
    "default-drops",
    "v5-clean",
    "v5-drops",
    "v5-off-clean",
    "v5-off-drops",
)
LABELS = (
    "AnyMimic residual",
    "ProtoMotions Mimic",
    "Mini-Brain v5, live loads",
    "Mini-Brain v5, masked loads",
)


def jump_comparison(media):
    """Show the same seed, trial and instant at both budgets, with actual collider clearance."""
    model = mujoco.MjModel.from_xml_path("assets/spineback.xml")
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    name = "study-default-clean-s0"
    with np.load(OUT / name / "1280/jump.npz") as trace:
        video_frame = int(trace["pos"][:, 0, 0, 2].argmax()) // 2
    frame = video_frame * 2
    panels = []
    for epoch in (640, 1280):
        with np.load(OUT / name / str(epoch) / "jump.npz") as trace:
            names = trace["body_names"].tolist()
            lowest = []
            for paw in ("fpaw_L", "fpaw_R", "hpaw_L", "hpaw_R"):
                geom = model.geom(paw + "_collision").id
                body = names.index(paw)
                local = (
                    Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(
                        corners * model.geom_size[geom]
                    )
                    + model.geom_pos[geom]
                )
                world = (
                    Rotation.from_quat(trace["rot"][frame, 0, body]).apply(local)
                    + trace["pos"][frame, 0, body]
                )
                lowest.append(world[:, 2].min())
            stamp = frame * float(trace["dt"])
        clip = OUT / "films" / str(epoch) / "default-clean/clean/jump.mp4"
        capture = cv2.VideoCapture(str(clip))
        capture.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Could not decode frame {video_frame} of {clip}")
        panel = np.full((478, 660, 3), (45, 44, 31), np.uint8)
        panel[:440] = cv2.resize(image, (660, 440), interpolation=cv2.INTER_AREA)
        caption = f"{epoch:,} updates   |   {stamp:.1f} s   |   lowest paw {min(lowest):.2f} m"
        cv2.putText(
            panel,
            caption,
            (16, 465),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (243, 244, 235),
            1,
            cv2.LINE_AA,
        )
        panels.append(panel)
    if not cv2.imwrite(str(media / "study-mimic-jump.jpg"), np.hstack(panels)):
        raise RuntimeError("Could not write jump comparison")


def render_trial(folder, group, action, epoch, condition):
    data = OUT / name_for(condition, 0) / str(epoch)
    with np.load(data / f"{action}.npz") as tr:
        i = 0 if group == "clean" else 32
        sample = {k: tr[k][:, i : i + 1] for k in ("pos", "rot")}
        sample.update(body_names=tr["body_names"], dt=tr["dt"])
        if i:
            sample.update(
                spheres=tr["spheres"][:, i - 16],
                drops=tr["drops"][i - 16],
                radii=tr["radii"],
            )
        np.savez_compressed(folder / f"{action}.npz", **sample)
    dest = folder / f"{action}.mp4"
    if not dest.exists():
        tmp = dest.with_suffix(".part.mp4")
        with (folder / f"{action}.log").open("w") as log:
            subprocess.run(
                [
                    "./run",
                    "render",
                    str(folder / f"{action}.npz"),
                    str(tmp),
                    "--stride",
                    "2",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        tmp.replace(dest)
    row = json.loads((data / "metrics.json").read_text())[action][group][0]
    return cv2.VideoCapture(str(dest), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]), [
        e["frame"] for e in row.get("events", []) if e["hit"]
    ]


def film(group, epoch, media):
    out = media / f"study-{group}-{epoch}.mp4"
    if out.exists():
        return
    tmp = out.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"1200x{424 * len(LABELS)}",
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
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for action in ACTIONS:
            panels = []
            for condition in NAMES:
                folder = OUT / "films" / str(epoch) / condition / group
                folder.mkdir(parents=True, exist_ok=True)
                panels.append(render_trial(folder, group, action, epoch, condition))
            count = int(panels[0][0].get(cv2.CAP_PROP_FRAME_COUNT))
            assert count and all(
                cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == count
                for cap, _ in panels
            )
            for f in range(count):
                canvas = np.full(
                    (424 * len(LABELS), 1200, 3), (41, 34, 28), dtype=np.uint8
                )
                for idx, (cap, hits) in enumerate(panels):
                    ok, frame = cap.read()
                    assert ok
                    x = (idx % 2) * 600
                    y = (idx // 2) * 424
                    canvas[y + 24 : y + 424, x : x + 600] = cv2.resize(
                        frame, (600, 400), interpolation=cv2.INTER_AREA
                    )
                    label = f"{LABELS[idx // 2]} | {'drop' if idx % 2 else 'clean'} training | {action} | {f / 15:.1f} s"
                    cv2.putText(
                        canvas,
                        label,
                        (x + 8, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.49,
                        (240, 235, 230),
                        1,
                        cv2.LINE_AA,
                    )
                    if any(hit <= 2 * f < hit + 8 for hit in hits):
                        cv2.putText(
                            canvas,
                            "sphere contact",
                            (x + 10, y + 52),
                            cv2.FONT_HERSHEY_DUPLEX,
                            0.55,
                            (30, 154, 255),
                            2,
                            cv2.LINE_AA,
                        )
                enc.stdin.write(canvas.tobytes())
            for cap, _ in panels:
                cap.release()
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("FFmpeg failed to encode the study reel")
    tmp.replace(out)
