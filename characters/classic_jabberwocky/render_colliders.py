"""Composite MJCF collision shapes over the released physics reel using its orthographic camera."""

import itertools
import json
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "reports/release"
ANGLES = np.arange(64) * (2 * np.pi / 64)
CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
CORNERS = np.array(list(itertools.product((-1, 1), repeat=3)))
EDGES = [
    (i, j)
    for i, j in itertools.combinations(range(8), 2)
    if np.count_nonzero(CORNERS[i] != CORNERS[j]) == 1
]
OFFSET = np.array([8.2, -5.0, 2.55])
DEPTH = OFFSET / np.linalg.norm(OFFSET)
RIGHT = np.cross([0.0, 0.0, 1.0], DEPTH)
RIGHT /= np.linalg.norm(RIGHT)
PROJECTION = np.stack([RIGHT, -np.cross(DEPTH, RIGHT)])
CAPSULE_COLOR = (224, 222, 38)  # OpenCV BGR
BOX_COLOR = (56, 183, 255)


def pixels(points):
    # Preserve subpixel motion during antialiased rasterization.
    return np.rint(points * 16).astype(np.int32)


def draw_shape(image, hull, lines, color):
    x, y, w, h = cv2.boundingRect(np.floor(hull).astype(np.int32))
    height, width = image.shape[:2]
    left, top = max(0, x - 3), max(0, y - 3)
    roi = image[top : min(height, y + h + 4), left : min(width, x + w + 4)]
    if not roi.size:
        return
    origin = np.array([left, top])
    contour = pixels(hull - origin)
    tinted = roi.copy()
    cv2.fillConvexPoly(tinted, contour, color, cv2.LINE_AA, shift=4)
    cv2.addWeighted(tinted, 0.19, roi, 0.81, 0, dst=roi)
    cv2.polylines(roi, [contour], True, (51, 55, 39), 3, cv2.LINE_AA, shift=4)
    cv2.polylines(roi, [contour], True, color, 1, cv2.LINE_AA, shift=4)
    for line in lines:
        cv2.polylines(
            roi, [pixels(line - origin)], False, color, 1, cv2.LINE_AA, shift=4
        )


def composite(frame, model, body_ids, pos, rot, camera_target):
    rotations = Rotation.from_quat(rot[body_ids])
    centers = pos[body_ids] + rotations.apply(model.geom_pos)
    orient = rotations * Rotation.from_quat(model.geom_quat, scalar_first=True)
    width, height = frame.shape[1], frame.shape[0]
    scale = width / 9.5

    def project(points):
        return (points - camera_target) @ PROJECTION.T * scale + np.array(
            [width, height]
        ) / 2

    for i in np.argsort(centers @ DEPTH):
        size = model.geom_size[i]
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = orient[i].apply([0.0, 0.0, size[1]])
            ends = project(np.stack((centers[i] - axis, centers[i] + axis)))
            points = (ends[:, None, :] + CIRCLE * size[0] * scale).reshape(-1, 2)
            color, lines = CAPSULE_COLOR, []
        elif model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
            points = project(centers[i] + orient[i].apply(CORNERS * size))
            color, lines = BOX_COLOR, [points[[a, b]] for a, b in EDGES]
        else:
            raise ValueError(f"Unsupported collider {model.geom(i).name}")
        hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
        draw_shape(frame, hull, lines, color)


def main():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/jabber.xml"))
    selections = json.loads((RELEASE / "selected.json").read_text())
    original = cv2.VideoCapture(str(ROOT / "exports/physics-motions.mp4"))
    if not original.isOpened():
        raise OSError("Could not open the physics reel")
    width, height, fps = [
        int(original.get(key))
        for key in (
            cv2.CAP_PROP_FRAME_WIDTH,
            cv2.CAP_PROP_FRAME_HEIGHT,
            cv2.CAP_PROP_FPS,
        )
    ]
    output = ROOT / "exports/physics-motions-colliders.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for name, spec in selections.items():
            clip = cv2.VideoCapture(str(RELEASE / (name + ".mp4")))
            count = int(clip.get(cv2.CAP_PROP_FRAME_COUNT))
            clip.release()
            if count == 0:
                raise ValueError(f"Empty source clip: {name}")
            with np.load(RELEASE / spec["file"]) as d:
                names = list(d["body_names"])
                ids = [names.index(model.body(int(b)).name) for b in model.geom_bodyid]
                stride = round(1 / (fps * float(d["dt"])))
                pos = d["pos"][::stride, spec["trial"]][:count].copy()
                rot = d["rot"][::stride, spec["trial"]][:count]
            assert len(pos) == count
            pos[:, :, :2] -= pos[0, 0, :2].copy()
            for f in range(count):
                ok, frame = original.read()
                if not ok:
                    raise EOFError(f"Missing video frame {name} {f}")
                xy = pos[max(0, f - 5) : min(count, f + 6), 0, :2].mean(0)
                target = np.array(
                    [xy[0], xy[1] + 0.65, 2.6 if name == "jump_attack" else 2.1]
                )
                composite(frame, model, ids, pos[f], rot[f], target)
                writer.stdin.write(frame.tobytes())
        if original.read()[0]:
            raise ValueError("Unmatched frames at end of the physics reel")
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Encoding failed")
    original.release()


if __name__ == "__main__":
    main()
