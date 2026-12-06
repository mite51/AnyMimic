"""Measure balance, timing, paw slip and post-impact recovery on the same physical trials."""

import itertools
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from comparison.measure import impact_metrics, posture
from quadruped.metrics import measure

ACTIONS = ("walk", "run", "stalk", "jump")
CORNERS = np.array(list(itertools.product((-1, 1), repeat=3)))


def foot_metrics(pos, rot, contacts, ref_contacts, dt, model, indices, names):
    """Horizontal speed of the material point at the lowest contacting paw corner."""
    slide = []
    matches = strikes = expected = 0
    for i in indices:
        geom = model.geom(names[i] + "_collision").id
        corners = (
            Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(
                CORNERS * model.geom_size[geom]
            )
            + model.geom_pos[geom]
        )
        points = (
            np.einsum("tij,kj->tki", Rotation.from_quat(rot[:, i]).as_matrix(), corners)
            + pos[:, i, None, :]
        )
        stance = np.flatnonzero(contacts[:-1, i] & contacts[1:, i])
        corner = points[stance, :, 2].argmin(axis=1)
        slide.extend(
            np.linalg.norm(
                points[stance + 1, corner, :2] - points[stance, corner, :2], axis=1
            )
            / dt
        )
        actual = np.flatnonzero(contacts[1:, i] & ~contacts[:-1, i])
        target = np.flatnonzero(ref_contacts[1:, i] & ~ref_contacts[:-1, i])
        strikes += len(actual)
        expected += len(target)
        # Chronological one-to-one matching within two control frames.
        a = b = 0
        while a < len(actual) and b < len(target):
            delta = actual[a] - target[b]
            if abs(delta) <= 2:
                matches += 1
                a += 1
                b += 1
            elif delta < 0:
                a += 1
            else:
                b += 1
    return dict(
        stance_slip_m_s=float(np.mean(slide)) if slide else None,
        timing_hits=matches,
        actual_strikes=strikes,
        reference_strikes=expected,
    )


def analyze_action(path):
    with np.load(path) as store:
        t = {k: store[k] for k in store.files}
    assert t["pos"].shape[1:3] == (48, 27)
    assert all(np.isfinite(t[k]).all() for k in ("pos", "rot", "spheres", "ref"))
    names = t["body_names"].tolist()
    model = mujoco.MjModel.from_xml_path("assets/spineback.xml")
    feet = [
        names.index(paw + "_" + side) for paw in ("fpaw", "hpaw") for side in ("L", "R")
    ]
    dt = float(t["dt"])
    rows = measure(path.stem, t)["trials"]
    tilt, upright = posture(t["pos"][:, :, 0], t["rot"][:, :, 0])
    common_end = min(150, len(tilt) - 1)
    for i, row in enumerate(rows):
        pos, ref, rot = t["pos"][:, i], t["ref"][:, i], t["rot"][:, i]
        row.update(
            foot_metrics(
                pos,
                rot,
                t["contacts"][:, i].astype(bool),
                t["ref_contacts"][:, i] > 0.5,
                dt,
                model,
                feet,
                names,
            )
        )
        error = np.linalg.norm(pos - ref, axis=-1)
        row.update(
            upright=bool(upright[-1, i]),
            panel_upright=bool(upright[common_end, i]),
            end_tilt_deg=float(tilt[-1, i]),
            tracking_pass=bool(error.max() <= 0.5),
            phase_s=float(t["starts"][i % 16]),
            phase_index=i % 16,
        )
        if i < 16:
            continue
        releases = t["drops"][i - 16]
        check = impact_metrics(
            dict(
                t,
                pos=pos[:, None],
                rot=rot[:, None],
                drops=releases,
                spheres=t["spheres"][:, i - 16],
            )
        )
        shape_error = np.linalg.norm(
            (pos - pos[:, :1]) - (ref - ref[:, :1]), axis=-1
        ).mean(axis=1)
        diff = pos[:, 0, :2] - ref[:, 0, :2]
        v_err = np.linalg.norm(np.gradient(diff, dt, axis=0), axis=-1)
        stable = upright[:, i] & (shape_error < 0.20) & (v_err < 0.65)
        for slot, event in enumerate(check["drops"]):
            if not event["hit"]:
                continue
            frame = event["frame"]
            stop = int(releases[slot + 1]) if slot + 1 < len(releases) else len(stable)
            window = stable[frame:stop]
            good = (
                np.flatnonzero(
                    np.convolve(window.astype(int), np.ones(6, dtype=int), "valid") == 6
                )
                if len(window) >= 6
                else []
            )
            event.update(
                pre_stable=bool(stable[max(0, frame - 3) : frame].all()),
                observed_s=float(max(0, stop - frame) * dt),
                stable_again=bool(len(good)),
                recovery_s=float(good[0] * dt) if len(good) else None,
            )
        row["events"] = check["drops"]
    return {
        label: rows[i : i + 16]
        for i, label in ((0, "clean"), (16, "fixed"), (32, "heldout"))
    }


def analyze(directory):
    target = directory / "metrics.json"
    if target.exists():
        return json.loads(target.read_text())
    data = {a: analyze_action(directory / f"{a}.npz") for a in ACTIONS}
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(target)
    return data


def summary(data):
    clean = [v["clean"] for v in data.values()]
    result = dict(
        error_m=float(
            np.mean(
                [np.median([r["mean_error_m"] for r in action]) for action in clean]
            )
        ),
        clean_pass=sum(row["tracking_pass"] for action in clean for row in action),
        jump_m=float(np.median([r["peak_clearance_m"] for r in data["jump"]["clean"]])),
    )
    for group in ("clean", "fixed", "heldout"):
        rows = [r for a in ACTIONS for r in data[a][group]]
        result[group + "_upright"] = sum(
            r["panel_upright"] if group != "clean" else r["upright"] for r in rows
        )
        result[group + "_slip_m_s"] = float(
            np.median(
                [r["stance_slip_m_s"] for r in rows if r["stance_slip_m_s"] is not None]
            )
        )
        gait = [r for a in ACTIONS[:3] for r in data[a][group]]
        denom = sum(r["actual_strikes"] + r["reference_strikes"] for r in gait)
        result[group + "_strike_f1"] = (
            2 * sum(r["timing_hits"] for r in gait) / max(1, denom)
        )
        if group == "clean":
            continue
        events = [e for r in rows for e in r["events"] if e["hit"]]
        qualified = [e for e in events if e["pre_stable"]]
        regained = [e["recovery_s"] for e in qualified if e["stable_again"]]
        result.update(
            {
                group + "_hits": len(events),
                group + "_eligible": len(qualified),
                group + "_recovered": len(regained),
                group + "_recovery_s": float(np.median(regained)) if regained else None,
            }
        )
    return result
