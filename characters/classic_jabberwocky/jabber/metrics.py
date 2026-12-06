import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def measure(name, trace):
    pos, rot, contact, ref = [trace[k] for k in ("pos", "rot", "contacts", "ref")]
    dt = float(trace["dt"])
    names = list(trace["body_names"])
    model = mujoco.MjModel.from_xml_path("assets/jabber.xml")
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    bk = {
        b["name"]: b
        for b in json.loads(Path("source/rig_info.json").read_text())["bones"]
    }

    def offset(n, local):
        i = names.index(n)
        return pos[:, :, i] + Rotation.from_quat(rot[:, :, i].reshape(-1, 4)).apply(
            local
        ).reshape(*pos.shape[:2], 3)

    soles = []
    for side in ("L", "R"):
        side_points = []
        for part in ("foot", "toe"):
            n = part + "_" + side
            g = model.geom(n + "_collision").id
            local = (
                Rotation.from_quat(model.geom_quat[g], scalar_first=True).apply(
                    corners * model.geom_size[g]
                )
                + model.geom_pos[g]
            )
            side_points.extend(offset(n, p)[:, :, 2] for p in local)
        soles.append(np.min(side_points, axis=0))
    clearance = np.min(soles, axis=0)
    com = (
        sum(model.body(n).mass[0] * offset(n, model.body(n).ipos) for n in names)
        / model.body_mass.sum()
    )
    tail = offset("tail6", [0, bk["tail6"]["length"], 0])
    head = Rotation.from_quat(rot[:, :, names.index("head")].reshape(-1, 4))
    front = (
        Rotation.from_matrix(np.asarray(bk["head"]["matrix_local"])[:3, :3])
        .inv()
        .apply([0, -1, 0])
    )
    direction = head.apply(front).reshape(*pos.shape[:2], 3)
    yaw = np.unwrap(np.arctan2(direction[:, :, 0], -direction[:, :, 1]), axis=0)
    tail_yaw = np.unwrap(
        np.arctan2((tail - pos[:, :, 0])[:, :, 0], (tail - pos[:, :, 0])[:, :, 1]),
        axis=0,
    )
    trials = []
    for i in range(pos.shape[1]):
        active = [
            contact[:, i, [names.index(p + "_" + s) for p in ("foot", "toe")]].any(
                axis=1
            )
            for s in ("L", "R")
        ]
        strikes = [
            int(np.count_nonzero(~a[:-1].astype(bool) & a[1:].astype(bool)))
            for a in active
        ]
        early = trace["done"][:, i].astype(bool)
        displacement = pos[-1, i, 0] - pos[0, i, 0]
        final_dist = np.linalg.norm(
            pos[-15:, i, 0, :2] - pos[-1, i, 0, :2], axis=1
        ).max()
        rec = dict(
            start_s=float(trace["starts"][i]),
            duration_s=(len(pos) - 1) * dt,
            first_done=int(np.flatnonzero(early)[0]) if early.any() else None,
            forward_m=float(-displacement[1]),
            lateral_m=float(displacement[0]),
            foot_strikes=strikes,
            position_error_m=float(
                np.linalg.norm(pos[:, i] - ref[:, i], axis=-1).mean()
            ),
            head_yaw_span_deg=float(np.rad2deg(np.ptp(yaw[:, i]))),
            tail_sweep_deg=float(np.rad2deg(np.ptp(tail_yaw[:, i]))),
            tail_tip_peak_m_s=float(
                np.linalg.norm(np.diff(tail[:, i], axis=0) / dt, axis=1).max()
            ),
            both_feet_peak_clearance_m=float(clearance[:, i].max()),
            com_rise_m=float(com[:, i, 2].max() - com[0, i, 2]),
            final_both_feet_contact=bool((active[0][-8:] & active[1][-8:]).any()),
            final_double_support_fraction=float(
                np.mean(active[0][-15:] & active[1][-15:])
            ),
            final_root_height_m=float(pos[-1, i, 0, 2]),
            end_drift_m=float(final_dist),
            airtime_s=float(
                np.sum(
                    (clearance[:, i] > 0.05)
                    & ~active[0].astype(bool)
                    & ~active[1].astype(bool)
                )
                * dt
            ),
        )
        trials.append(rec)
    return dict(action=name, full_standing_height_m=3.6, trials=trials)
