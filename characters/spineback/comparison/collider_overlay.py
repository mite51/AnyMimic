"""Composite MJCF collision shapes over the released physics reel using its orthographic camera."""

import itertools

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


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


def composite(frame, model, body_ids, pos, rot, camera_target, spheres, radii):
    rotations = Rotation.from_quat(rot[body_ids])
    centers = pos[body_ids] + rotations.apply(model.geom_pos)
    orient = rotations * Rotation.from_quat(model.geom_quat, scalar_first=True)
    width, height = frame.shape[1], frame.shape[0]
    scale = width / 7.35

    def project(points):
        return (points - camera_target) @ PROJECTION.T * scale + np.array(
            [width, height]
        ) / 2

    original = frame.copy()
    ball_layers = []
    for center, radius in zip(spheres, radii):
        u, v = project(center)
        r = scale * radius
        x0, x1 = max(0, int(u - r)), min(width, int(u + r) + 1)
        y0, y1 = max(0, int(v - r)), min(height, int(v + r) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (u - xx) ** 2 + (v - yy) ** 2
        front = center @ DEPTH + np.sqrt(np.maximum(r * r - disk, 0)) / scale
        ball_layers.append((np.s_[y0:y1, x0:x1], disk < r * r, front))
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
        for roi, disk, front in ball_layers:
            occluded = disk & (front > centers[i] @ DEPTH)
            np.copyto(frame[roi], original[roi], where=occluded[:, :, None])
