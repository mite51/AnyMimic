"""Estimate accumulated horizontal sole slip during complete ground contacts."""

import itertools
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def stance_slip(positions, rotations, contacts, names, model_path="assets/troll.xml"):
    model = ET.parse(model_path)
    signs = np.array(list(itertools.product((-1, 1), repeat=3)))
    all_stances = [[] for _ in range(positions.shape[1])]
    for side in ("L", "R"):
        points = []
        active = []
        for stem in ("foot", "toe"):
            name = f"{stem}_{side}"
            body = names.index(name)
            geom = model.find(f".//geom[@name='{name}_collision']")
            sizes = np.fromstring(geom.attrib["size"], sep=" ")
            center = np.fromstring(geom.attrib["pos"], sep=" ")
            quat = np.fromstring(geom.attrib["quat"], sep=" ")
            corners = (
                Rotation.from_quat(quat, scalar_first=True).apply(signs * sizes)
                + center
            )
            quats = rotations[:, :, body]
            mats = (
                Rotation.from_quat(quats.reshape(-1, 4))
                .as_matrix()
                .reshape(*quats.shape[:2], 3, 3)
            )
            points.append(
                np.einsum("teij,cj->teci", mats, corners) + positions[:, :, body, None]
            )
            active.append(contacts[:, :, body])
        points = np.concatenate(points, axis=2)
        active = np.stack(active, axis=-1)
        on_ground = active.any(axis=2)
        heights = np.where(np.repeat(active, 8, axis=2), points[..., 2], np.inf)
        lowest = heights[:-1].argmin(axis=2)
        # Follow the same physical corner across two adjacent frames. Switch
        # corners for the next interval as the supporting foot rolls onto its toe.
        delta = np.diff(points[..., :2], axis=0)
        moves = np.linalg.norm(
            delta[np.arange(len(delta))[:, None], np.arange(delta.shape[1]), lowest],
            axis=2,
        )
        for i, samples in enumerate(all_stances):
            starts = np.flatnonzero(~on_ground[:-1, i] & on_ground[1:, i]) + 1
            ends = np.flatnonzero(on_ground[:-1, i] & ~on_ground[1:, i])
            for begin in starts:
                after = ends[ends >= begin]
                if len(after) and after[0] > begin + 1:
                    samples.append(float(moves[begin : after[0], i].sum()))
    return [float(np.median(s)) if s else None for s in all_stances]
