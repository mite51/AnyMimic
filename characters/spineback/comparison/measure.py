"""Compare fixed-budget checkpoints on the same physical and tracking criteria."""

from pathlib import Path
import hashlib
import json
import re

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ACTIONS = ("walk", "run", "stalk", "jump")
RUNS = ("default-clean", "v5-clean", "default-drops", "v5-drops")
BASE = Path("reports/comparison")
MODEL = "assets/spineback.xml"


def posture(pos, quat):
    up_z = 1 - 2 * (quat[..., 0] ** 2 + quat[..., 1] ** 2)
    tilt = np.rad2deg(np.arccos(np.clip(up_z, -1.0, 1.0)))
    return tilt, (tilt < 60.0) & (pos[..., 2] > 0.85)


def impact_metrics(trace):
    """Use the same isolated pre-ground impulse test as the original sphere evaluation."""
    model = mujoco.MjModel.from_xml_path(MODEL)
    names = trace["body_names"].tolist()
    pos, rot = trace["pos"][:, 0], trace["rot"][:, 0]
    dt = float(trace["dt"])
    raw = trace["spheres"]
    frames = np.arange(len(pos))
    tilt, upright = posture(pos[:, 0], rot[:, 0])
    events = []
    for slot, release in enumerate(trace["drops"]):
        radius = trace["radii"][slot]
        ball = raw[:, slot, :3]
        dv = np.diff(raw[:, slot, 7:10], axis=0) - [0.0, 0.0, -9.81 * dt]
        impulse = np.r_[0.0, np.linalg.norm(dv, axis=1)]
        all_gaps = []
        for g in range(model.ngeom):
            body = names.index(model.body(model.geom_bodyid[g]).name)
            local = (
                Rotation.from_quat(rot[:, body]).inv().apply(ball - pos[:, body])
                - model.geom_pos[g]
            )
            local = (
                Rotation.from_quat(model.geom_quat[g], scalar_first=True)
                .inv()
                .apply(local)
            )
            size = model.geom_size[g]
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                local[:, 2] -= np.clip(local[:, 2], -size[1], size[1])
                gap = np.linalg.norm(local, axis=1) - size[0]
            else:
                assert model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                gap = np.linalg.norm(np.maximum(abs(local) - size, 0), axis=1)
            all_gaps.append(gap - radius)
        gaps = np.array(all_gaps)
        ground = np.flatnonzero((frames > release) & (ball[:, 2] < radius + 0.045))
        isolated = np.ones(len(pos), dtype=bool)
        for j in range(len(trace["drops"])):
            if j != slot:
                isolated &= (
                    np.linalg.norm(raw[:, j, :3] - ball, axis=1) > 2 * radius + 0.08
                )
        hit = np.flatnonzero(
            (frames > release)
            & (frames < (ground[0] if len(ground) else len(pos)))
            & isolated
            & (impulse > 0.5)
            & (gaps.min(0) < 0.12)
        )
        event = dict(
            release_s=float(release * dt),
            mass_kg=float(trace["masses"][slot]),
            hit=bool(len(hit)),
        )
        if len(hit):
            f = int(hit[0])
            event.update(
                time_s=f * dt,
                frame=f,
                link=model.body(model.geom_bodyid[np.argmin(gaps[:, f])]).name,
                delta_v_m_s=float(impulse[f]),
                upright_before=bool(upright[f - 1]),
            )
        events.append(event)
    low = np.convolve((~upright).astype(int), np.ones(6, dtype=int), mode="valid")
    low_frames = np.flatnonzero(low == 6)
    first_low = float(low_frames[0] * dt) if len(low_frames) else None
    return dict(
        drops=events,
        first_sustained_low_or_tilted_s=first_low,
        hits=sum(e["hit"] for e in events),
        upright=bool(upright[-1]),
        end_height_m=float(pos[-1, 0, 2]),
        end_tilt_deg=float(tilt[-1]),
        forward_m=float(pos[0, 0, 1] - pos[-1, 0, 1]),
        duration_s=float((len(pos) - 1) * dt),
    )


def clean_metrics(folder, action):
    trace = np.load(folder / f"{action}.npz")
    pos = trace["pos"]
    tilt, upright = posture(pos[:, :, 0], trace["rot"][:, :, 0])
    worst = np.linalg.norm(pos - trace["ref"], axis=-1).max(axis=(0, 2))
    rows = json.loads((folder / f"{action}.json").read_text())["trials"]
    assert len(rows) == 16 and np.isfinite(worst).all()
    result = {
        k: float(np.median([r[k] for r in rows]))
        for k in (
            "speed_m_s",
            "forward_m",
            "peak_clearance_m",
            "mean_error_m",
            "mean_root_m",
            "airtime_s",
        )
    }
    return dict(
        **result,
        upright=int(upright[-1].sum()),
        within_05=int((worst <= 0.5).sum()),
        within_1=int((worst <= 1.0).sum()),
        end_tilt_deg=float(np.median(tilt[-1])),
        grounded_upright=sum(
            bool(stand and r["final_contacts"] == 4)
            for stand, r in zip(upright[-1], rows)
        ),
        pose_error_range_m=[
            float(min(r["mean_error_m"] for r in rows)),
            float(max(r["mean_error_m"] for r in rows)),
        ],
    )


def panel_metrics(path):
    with np.load(path) as raw:
        tr = {key: raw[key] for key in raw.files}
    pos, rot = tr["pos"], tr["rot"]
    assert pos.shape[1] == 32 and tr["spheres"].shape[1:3] == (16, 3)
    assert np.isfinite(pos).all() and np.isfinite(tr["spheres"]).all()
    tilt, upright = posture(pos[:, :, 0], rot[:, :, 0])
    error = np.linalg.norm(pos - tr["ref"], axis=-1).mean(axis=(0, 2))
    # Measure initial agreement, removing world placement on the flat terrain.
    start = pos[0].copy()
    start[:, :, :2] -= start[:, :1, :2].copy()
    initial_gap = np.linalg.norm(start[:16] - start[16:], axis=-1).max()
    counts = []
    for i in range(16):
        trace = dict(
            tr,
            pos=pos[:, i : i + 1],
            rot=rot[:, i : i + 1],
            spheres=tr["spheres"][:, i],
        )
        counts.append(impact_metrics(trace)["hits"])
    return dict(
        starts=tr["starts"].tolist(),
        verified_hits=sum(counts),
        scheduled=16 * len(tr["drops"]),
        control_upright=int(upright[-1, 16:].sum()),
        impact_upright=int(upright[-1, :16].sum()),
        control_tilt_deg=float(np.median(tilt[-1, 16:])),
        impact_tilt_deg=float(np.median(tilt[-1, :16])),
        control_error_m=float(np.median(error[16:])),
        impact_error_m=float(np.median(error[:16])),
        median_paired_error_increase_m=float(np.median(error[:16] - error[16:])),
        lost_upright=int(np.sum(upright[-1, 16:] & ~upright[-1, :16])),
        gained_upright=int(np.sum(~upright[-1, 16:] & upright[-1, :16])),
        initial_max_link_difference_m=float(initial_gap),
    )


def training(name):
    folder = Path("results") / name
    ck = folder / "last.ckpt"
    state = torch.load(ck, weights_only=False, map_location="cpu")
    assert (state["epoch"], state["step_count"]) == (160, 5242880)
    events = sorted(
        folder.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime
    )
    tags = {
        "episode_steps": "info/episode_length",
        "reward": "env/total_env_reward_mean",
        "training_minutes": "times/training_minutes",
        "tracking_terminations": "env/termination/tracking_error_mean",
    }
    series = {}
    for label, tag in tags.items():
        points = {}
        for path in events:
            event = EventAccumulator(str(path)).Reload()
            points.update({p.step: p.value for p in event.Scalars(tag)})
        series[label] = [points[k] for k in sorted(points)]
    assert len(series["episode_steps"]) == 160
    result = dict(
        updates=state["epoch"],
        transitions=state["step_count"],
        minutes=series["training_minutes"][-1],
        sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
        series=series,
    )
    for role in ("actor", "critic"):
        steps = [
            int(v["step"])
            for v in state[f"{role}_optimizer"]["state"].values()
            if "step" in v
        ]
        result[f"{role}_optimizer_steps"] = max(steps)
    if name.startswith("v5"):
        reflex = torch.load(
            "comparison/spineback_minibrain_v5.pt",
            weights_only=False,
            map_location="cpu",
        )
        shared = reflex["model_state_dict"]
        assert all(
            torch.equal(v, state["model"]["_actor.minibrain." + k])
            for k, v in shared.items()
        )
        result["unchanged_reflex_tensors"] = len(shared)
        result["reflex_source_sha256"] = reflex["extra_metadata"]["source_sha256"]
    if name.endswith("-drops"):
        log = (BASE / f"{name}.train.log").read_text()
        matches = re.findall(
            r"Training drops step=(\d+) releases=(\d+) airborne_impulses=(\d+)", log
        )
        steps, releases, hits = map(int, matches[-1])
        assert steps >= 5120 and releases >= hits > 0
        result.update(releases=releases, airborne_impulses=hits)
    return result


def main():
    results = {}
    for name in ("spineback", *RUNS):
        original = name == "spineback"
        clean = Path("reports/release") if original else BASE / name / "clean"
        impacts = (
            Path("reports/heavy-drops-1250kg") if original else BASE / name / "impacts"
        )
        results[name] = {
            "train": json.loads(Path("reports/training.json").read_text())
            if original
            else training(name),
            "clean": {a: clean_metrics(clean, a) for a in ACTIONS},
            "panel": {
                a: panel_metrics(BASE / name / "panel" / f"{a}.npz") for a in ACTIONS
            },
            "impacts": {
                a: impact_metrics(np.load(impacts / f"{a}.npz")) for a in ACTIONS
            },
        }
    (BASE / "measurements.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
