"""Produce the phase-aligned authored / simulated walk and rig drawings for Part I."""

from pathlib import Path
import shutil
import subprocess

import cv2
import mujoco
import numpy as np
import torch
from comparison.collider_overlay import composite, PROJECTION

MEDIA = Path("../../runs/physics-session/media")
WORK = Path("reports/long-study/pipeline")


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    src = np.load("reports/long-study/study-anymove-clean-s0/160/walk.npz")
    names = src["body_names"].tolist()
    m = torch.load("motions/walk.motion", map_location="cpu", weights_only=False)
    n = len(src["pos"])
    reference = m["rigid_body_pos"][1 : n + 1].numpy()
    ref = src["ref"][:, 0]
    align = np.linalg.norm(
        (ref - ref[:, :1]) - (reference - reference[:, :1]), axis=-1
    ).max()
    assert align < 0.001
    for label, pos, rot in [
        ("authored", reference, m["rigid_body_rot"][1 : n + 1].numpy()),
        ("simulated", src["pos"][:, 0], src["rot"][:, 0]),
    ]:
        d = WORK / label
        d.mkdir(exist_ok=True)
        np.savez_compressed(
            d / "walk.npz",
            pos=pos[:, None],
            rot=rot[:, None],
            body_names=names,
            dt=float(src["dt"]),
        )
        with (d / "render.log").open("w") as f:
            subprocess.run(
                [
                    "./run",
                    "render",
                    str(d / "walk.npz"),
                    str(d / "walk.mp4"),
                    "--stride",
                    "2",
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
    vf = "[0:v]scale=600:400,drawtext=text='Authored reference':x=12:y=12:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[a];[1:v]scale=600:400,drawtext=text='PhysX rollout':x=12:y=12:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[b];[a][b]hstack=inputs=2"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(WORK / "authored/walk.mp4"),
            "-i",
            str(WORK / "simulated/walk.mp4"),
            "-filter_complex",
            vf,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(MEDIA / "pipeline-walk.mp4"),
        ],
        check=True,
    )
    model = mujoco.MjModel.from_xml_path("assets/spineback.xml")
    pos = m["rigid_body_pos"][0].numpy().copy()
    pos[:, :2] -= pos[:1, :2].copy()
    ids = [names.index(model.body(int(b)).name) for b in model.geom_bodyid]
    target = np.array([0.0, 0.05, 1.39])
    # Crop a wide orthographic projection around the common rig.
    image = np.full((540, 1100, 3), (224, 233, 229), dtype=np.uint8)
    projected = np.rint(
        (pos - target) @ PROJECTION.T * (1100 / 7.35) + [550, 270]
    ).astype(int)
    for i, name in enumerate(names):
        parent = model.body_parentid[model.body(name).id]
        if parent:
            cv2.line(
                image,
                tuple(projected[i]),
                tuple(projected[names.index(model.body(parent).name)]),
                (96, 83, 38),
                4,
                cv2.LINE_AA,
            )
    for p in projected:
        cv2.circle(image, tuple(p), 5, (40, 50, 26), -1, cv2.LINE_AA)
    cv2.imwrite(str(MEDIA / "pipeline-skeleton.png"), image[:, 140:960])
    image[:] = (224, 233, 229)
    composite(image, model, ids, pos, m["rigid_body_rot"][0].numpy(), target, [], [])
    cv2.imwrite(str(MEDIA / "pipeline-colliders.png"), image[:, 140:960])
    shutil.copy2("../../runs/spineback/mesh-preview.png", MEDIA / "pipeline-mesh.png")


if __name__ == "__main__":
    main()
