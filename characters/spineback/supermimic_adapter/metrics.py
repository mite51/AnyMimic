"""Common tracking, posture and paw-clearance measures for saved body states."""

import itertools

import numpy as np
from scipy.spatial.transform import Rotation


def analyze(model, trace):
    pos, quat = trace["pos"], trace["quat_wxyz"]
    error = np.linalg.norm(pos - trace["reference"], axis=-1)
    per_trial_error = error.mean(axis=(0, 2))
    max_error = error.max(axis=(0, 2))
    up_z = 1 - 2 * (quat[:, :, 0, 1] ** 2 + quat[:, :, 0, 2] ** 2)
    upright = (up_z > 0.5) & (pos[:, :, 0, 2] > 0.85)
    names = list(trace["body_names"])
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    paw_lowest = []
    for name in ("fpaw_L", "fpaw_R", "hpaw_L", "hpaw_R"):
        body = names.index(name)
        geom = model.geom(name + "_collision").id
        local = (
            Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(
                corners * model.geom_size[geom]
            )
            + model.geom_pos[geom]
        )
        rotations = Rotation.from_quat(
            quat[:, :, body].reshape(-1, 4), scalar_first=True
        )
        rotation_z = rotations.as_matrix().reshape(*pos.shape[:2], 3, 3)[:, :, 2]
        paw_lowest.append((rotation_z @ local.T).min(axis=2) + pos[:, :, body, 2])
    clearance = np.min(paw_lowest, axis=0)
    dt = float(trace["dt"])
    peak = clearance.max(axis=0)
    speed = (pos[0, :, 0, 1] - pos[-1, :, 0, 1]) / ((len(pos) - 1) * dt)
    return {
        "upright": int(upright[-1].sum()),
        "trials": pos.shape[1],
        "tracking_pass": int((max_error <= 0.5).sum()),
        "mean_link_error_m": float(error.mean()),
        "median_trial_mean_link_error_m": float(np.median(per_trial_error)),
        "median_speed_m_s": float(np.median(speed)),
        "median_peak_all_paw_clearance_m": float(np.median(peak)),
        "control_steps_per_trial": len(pos),
        "per_trial": [
            {
                "start_frame": int(trace["starts_frames"][i]),
                "mean_link_error_m": float(per_trial_error[i]),
                "max_link_error_m": float(max_error[i]),
                "finished_upright": bool(upright[-1, i]),
                "tracking_pass": bool(max_error[i] <= 0.5),
                "peak_all_paw_clearance_m": float(peak[i]),
                "all_paw_clearance_above_15mm_s": float(
                    (clearance[:, i] > 0.015).sum() * dt
                ),
                "speed_m_s": float(speed[i]),
            }
            for i in range(pos.shape[1])
        ],
    }
