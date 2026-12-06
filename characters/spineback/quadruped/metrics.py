"""Measure forward travel, stance, suspension and jump height on simulated quadruped feet."""

import itertools
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def measure(name, trace):
    names = list(trace["body_names"])
    dt = float(trace["dt"])
    pos, rot, ref = trace["pos"], trace["rot"], trace["ref"]
    m = mujoco.MjModel.from_xml_path("assets/spineback.xml")
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    low = []
    indices = []
    for part in ("fpaw", "hpaw"):
        for s in ("L", "R"):
            n = part + "_" + s
            i = names.index(n)
            indices.append(i)
            g = m.geom(n + "_collision").id
            local = (
                Rotation.from_quat(m.geom_quat[g], scalar_first=True).apply(
                    corners * m.geom_size[g]
                )
                + m.geom_pos[g]
            )
            body = (
                Rotation.from_quat(rot[:, :, i].reshape(-1, 4))
                .as_matrix()
                .reshape(*pos.shape[:2], 3, 3)
            )
            low.append((body[:, :, 2, :] @ local.T).min(axis=2) + pos[:, :, i, 2])
    lowest = np.min(low, axis=0)
    rows = []
    for i in range(pos.shape[1]):
        p = pos[:, i]
        forward = float(p[0, 0, 1] - p[-1, 0, 1])
        dur = (len(p) - 1) * dt
        active = trace["contacts"][:, i][:, indices].astype(bool)
        ends = np.where(trace["done"][:, i])[0]
        rows.append(
            dict(
                duration_s=dur,
                forward_m=forward,
                speed_m_s=forward / dur,
                lateral_m=float(p[-1, 0, 0] - p[0, 0, 0]),
                final_root_m=float(p[-1, 0, 2]),
                mean_root_m=float(p[:, 0, 2].mean()),
                mean_head_m=float(p[:, names.index("head"), 2].mean()),
                min_root_m=float(p[:, 0, 2].min()),
                peak_clearance_m=float(lowest[:, i].max()),
                airtime_s=float(
                    (~active.any(axis=1) & (lowest[:, i] > 0.015)).sum() * dt
                ),
                first_tracking_flag=int(ends[0]) if len(ends) else None,
                strikes=np.sum(~active[:-1] & active[1:], axis=0).tolist(),
                final_contacts=int(active[-5:].any(axis=0).sum()),
                mean_error_m=float(np.linalg.norm(p - ref[:, i], axis=-1).mean()),
                end_drift_m=float(np.linalg.norm(p[-1, 0, :2] - p[-12, 0, :2])),
            )
        )
    return dict(action=name, trials=rows)
