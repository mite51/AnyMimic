"""Overlay calibrated collision geometry on the matching measured troll skin reel."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shape(image, points, lines, color):
    hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    contour = np.rint(hull * 16).astype(np.int32)
    tinted = image.copy()
    cv2.fillConvexPoly(tinted, contour, color, cv2.LINE_AA, shift=4)
    cv2.addWeighted(tinted, 0.15, image, 0.85, 0, dst=image)
    cv2.polylines(image, [contour], True, (35, 45, 38), 3, cv2.LINE_AA, shift=4)
    cv2.polylines(image, [contour], True, color, 1, cv2.LINE_AA, shift=4)
    for line in lines:
        pixels = np.rint(line * 16).astype(np.int32)
        cv2.polylines(image, [pixels], False, (35, 45, 38), 3, cv2.LINE_AA, shift=4)
        cv2.polylines(image, [pixels], False, color, 1, cv2.LINE_AA, shift=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory", type=Path, default=ROOT / "reports/check100.npz"
    )
    parser.add_argument("--video", type=Path, default=ROOT / "reports/troll_walk.mp4")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/troll_walk_colliders.mp4"
    )
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    camera_path = ROOT / "render_camera.json"
    camera = json.loads(camera_path.read_text())
    model_path = ROOT / "assets/troll.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    with np.load(args.trajectory) as trace:
        if not 0 <= args.trial < trace["pos"].shape[1]:
            parser.error("trial is outside the recorded trajectory")
        indices = np.arange(0, len(trace["pos"]), args.stride)
        pos = trace["pos"][indices, args.trial].copy()
        pos[:, :, :2] -= pos[0, 0, :2].copy()
        rotations = trace["rot"][indices, args.trial].copy()
        names = trace["body_names"].tolist()
        fps = 1 / (float(trace["dt"]) * args.stride)
    width, height = camera["width"], camera["height"]
    video = cv2.VideoCapture(str(args.video))
    if not video.isOpened():
        raise RuntimeError("Could not open the measured skin video")
    if (
        int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    ) != (width, height):
        raise ValueError("Video resolution does not match the shared camera settings")
    if (
        int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(indices)
        or abs(video.get(cv2.CAP_PROP_FPS) - fps) > 1e-5
    ):
        raise ValueError("Video frames/fps do not match this trajectory and stride")
    body_rows = [names.index(model.body(int(i)).name) for i in model.geom_bodyid]
    depth = np.array(camera["offset"], dtype=float)
    depth /= np.linalg.norm(depth)
    right = np.cross([0.0, 0.0, 1.0], depth)
    right /= np.linalg.norm(right)
    down = -np.cross(depth, right)
    focal = width * camera["lens_mm"] / camera["sensor_width_mm"]
    theta = np.arange(48) * 2 * np.pi / 48
    ring = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    edges = [
        (i, j)
        for i, j in itertools.combinations(range(8), 2)
        if np.count_nonzero(corners[i] != corners[j]) == 1
    ]
    surfaces = []
    for geom in range(model.ngeom):
        size = model.geom_size[geom]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            sphere = np.concatenate(
                [
                    ring * np.cos(phi) + [0, 0, np.sin(phi)]
                    for phi in np.linspace(-np.pi / 2, np.pi / 2, 17)
                ]
            )
            vertices = np.vstack(
                [
                    sphere * size[0] + [0, 0, -size[1]],
                    sphere * size[0] + [0, 0, size[1]],
                ]
            )
            lines = [ring * size[0] + [0, 0, z] for z in (-size[1], size[1])]
            color = (224, 222, 38)
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            vertices = corners * size
            lines = [vertices[[i, j]] for i, j in edges]
            color = (56, 183, 255)
        else:
            raise ValueError("Unsupported collider: " + model.geom(geom).name)
        surfaces.append((vertices, lines, color))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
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
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in range(len(indices)):
            ok, image = video.read()
            if not ok:
                raise RuntimeError(f"Could not decode frame {frame}")
            window = camera["smoothing_half_window"]
            xy = pos[
                max(0, frame - window) : min(len(pos), frame + window + 1), 0, :2
            ].mean(0)
            origin = np.r_[xy, camera["target_height"]] + camera["offset"]

            def project(points):
                delta = points - origin
                z = -delta @ depth
                if (z <= 0).any():
                    raise ValueError("Collider crossed behind the camera")
                return np.column_stack(
                    [delta @ right / z, delta @ down / z]
                ) * focal + [width / 2, height / 2]

            body = Rotation.from_quat(rotations[frame, body_rows])
            centers = pos[frame, body_rows] + body.apply(model.geom_pos)
            orientations = body * Rotation.from_quat(model.geom_quat, scalar_first=True)
            for geom in np.argsort(centers @ depth):
                vertices, lines, color = surfaces[geom]
                world = orientations[geom].apply(vertices) + centers[geom]
                projected = project(world)
                outlines = [
                    project(orientations[geom].apply(line) + centers[geom])
                    for line in lines
                ]
                shape(image, projected, outlines, color)
            cv2.rectangle(image, (8, 8), (width - 8, 40), (28, 35, 31), -1)
            cv2.putText(
                image,
                "Cave troll | measured physics + colliders | update 100",
                (17, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.59,
                (244, 244, 239),
                1,
                cv2.LINE_AA,
            )
            encoder.stdin.write(image.tobytes())
    finally:
        video.release()
        encoder.stdin.close()
        status = encoder.wait()
    if status:
        raise RuntimeError(f"Encoder exited with {status}")
    metadata = {
        "frames": len(indices),
        "fps": fps,
        "trial": args.trial,
        "stride": args.stride,
        "colliders": model.ngeom,
        "source_trace_sha256": sha256(args.trajectory),
        "source_video_sha256": sha256(args.video),
        "collision_model_sha256": sha256(model_path),
        "camera_sha256": sha256(camera_path),
        "video_sha256": sha256(args.output),
        "note": "Actual MJCF capsules (cyan) and foot/toe boxes (amber), projected through the same perspective camera as the measured skinned rollout",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
