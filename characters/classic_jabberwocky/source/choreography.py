"""Author four character-specific references in the expanded AnyMove skeleton."""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicHermiteSpline

FPS = 30
NAMES = ("walk", "look_around", "tail_whip", "jump_attack")


def smooth(t):
    x = np.clip(t, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x * x)


def solve_foot(model, data, leg, target):
    body, rest, orientation, qi, vi, limits = leg
    jp = np.zeros((3, model.nv))
    jr = np.zeros_like(jp)
    for _ in range(40):
        mujoco.mj_forward(model, data)
        angle = Rotation.from_matrix(
            orientation @ data.xmat[body].reshape(3, 3).T
        ).as_rotvec()
        err = np.r_[target - data.xpos[body], 0.38 * angle]
        if np.linalg.norm(err) < 0.0007:
            break
        mujoco.mj_jacBody(model, data, jp, jr, body)
        J = np.vstack([jp[:, vi], 0.38 * jr[:, vi]])
        delta = J.T @ np.linalg.solve(J @ J.T + 0.0015 * np.eye(6), err)
        data.qpos[qi] = np.clip(
            data.qpos[qi] + np.clip(delta, -0.18, 0.18),
            limits[:, 0] + 0.001,
            limits[:, 1] - 0.001,
        )


def create_clips(model, bones):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    root = data.qpos[:3].copy()
    center = data.subtree_com[1].copy()
    legs = {}
    for side in ("L", "R"):
        body = model.body("foot_" + side).id
        js = [
            model.joint(f"{part}_{side}_{axis}").id
            for part in ("thigh", "shin", "hock", "foot")
            for axis in "xyz"
        ]
        legs[side] = (
            body,
            data.xpos[body].copy(),
            data.xmat[body].reshape(3, 3).copy(),
            model.jnt_qposadr[js],
            model.jnt_dofadr[js],
            model.jnt_range[js].copy(),
        )
    foot_center = np.mean(
        [data.geom_xpos[model.geom("foot_" + s + "_collision").id] for s in legs], 0
    )
    widths = abs(legs["L"][1][0] - legs["R"][1][0])
    bone_names = [b["name"] for b in bones]
    bases = {
        b["name"]: Rotation.from_matrix(np.array(b["matrix_local"])[:3, :3])
        for b in bones
    }
    addresses = {
        n: [model.jnt_qposadr[model.joint(n + "_" + a).id] for a in "xyz"]
        for n in bone_names[1:]
    }

    def bend(n, axis, deg):
        rot = (
            bases[n].inv()
            * Rotation.from_rotvec(np.asarray(axis) * np.deg2rad(deg))
            * bases[n]
        )
        data.qpos[addresses[n]] = rot.as_euler("XYZ")

    h = root[2]
    cycle = 1.4
    speed = 0.69 * h
    take = 1.2
    flight = 1.0
    land = take + flight
    V = 9.81 * flight / 2
    # A ballistic arc plus a leg tuck supplies the airborne foot clearance.
    crouch = 0.49 * h
    extension = 0.018 * h
    launch = -0.06 * h + extension
    jump_curve = CubicHermiteSpline(
        [0, 0.38, 0.90, take, land, land + 0.28, land + 0.79, 4.0],
        [-0.06 * h, -0.06 * h, -crouch, launch, launch, -crouch, -0.06 * h, -0.06 * h],
        [0, 0, 0, V, -V, 0, 0, 0],
    )
    for name, seconds in zip(NAMES, (cycle * 10 + 1.2, 5.6, 3.4, 4.0)):
        translations = []
        eulers = []
        quats = []
        for t in np.arange(round(seconds * FPS) + 1) / FPS:
            data.qpos[:] = model.qpos0
            data.qpos[:2] += foot_center[:2] - center[:2]
            data.qpos[2] -= 0.06 * h
            travel = 0.0
            foot_lift = 0.0
            phase = t / cycle
            if name == "walk":
                travel = speed * t
                data.qpos[0] += 0.14 * widths * np.cos(2 * np.pi * (phase - 0.27))
                data.qpos[2] += 0.018 * h * np.cos(4 * np.pi * phase)
                bend("upperarm_L", (1, 0, 0), 9 * np.sin(2 * np.pi * phase))
                bend("upperarm_R", (1, 0, 0), -9 * np.sin(2 * np.pi * phase))
            elif name == "look_around":
                scan = (
                    smooth((t - 0.32) / 0.75)
                    - 1.9 * smooth((t - 1.65) / 1.25)
                    + 0.9 * smooth((t - 3.65) / 0.95)
                )
                for n, deg in [
                    ("chest", 4),
                    ("neck", 12),
                    ("upper_neck", 18),
                    ("nape", 15),
                    ("head", 20),
                ]:
                    bend(n, (0, 0, 1), deg * scan)
            elif name == "tail_whip":
                for k in range(1, 7):
                    u = t - 0.036 * (k - 1)
                    sweep = (
                        -smooth((u - 0.25) / 0.68)
                        + 2.35 * smooth((u - 1.02) / 0.34)
                        - 1.65 * smooth((u - 1.43) / 0.65)
                        + 0.30 * smooth((u - 2.13) / 0.55)
                    )
                    bend(f"tail{k}", (0, 0, 1), sweep * (12 + k))
                bend(
                    "chest",
                    (0, 0, 1),
                    10
                    * (
                        smooth((t - 0.28) / 0.65)
                        - 2 * smooth((t - 1) / 0.48)
                        + smooth((t - 1.6) / 0.85)
                    ),
                )
            else:
                air = np.clip((t - take) / flight, 0, 1)
                in_flight = take < t < land
                z = (
                    launch + V * (t - take) - 0.5 * 9.81 * (t - take) ** 2
                    if in_flight
                    else float(jump_curve(t))
                )
                data.qpos[2] = root[2] + z
                travel = 0.75 * (
                    0.5 * 0.3 * smooth((t - 0.90) / 0.30)
                    + air * flight
                    + 0.5 * 0.28 * smooth((t - land) / 0.28)
                )
                if in_flight:
                    foot_lift = z - launch + 0.54 * h * np.sin(np.pi * air) ** 1.55
                reach = smooth((t - 0.90) / 0.40) - smooth((t - land) / 0.46)
                for side in legs:
                    bend("upperarm_" + side, (1, 0, 0), -32 * reach)
                    bend("forearm_" + side, (1, 0, 0), -12 * reach)
                bend("chest", (1, 0, 0), 12 * reach)
                bend("head", (1, 0, 0), -11 * reach)
            data.qpos[1] -= travel
            for side, leg in legs.items():
                target = leg[1].copy()
                if name == "walk":
                    ph = (phase + (0.5 if side == "R" else 0)) % 1
                    swing = np.clip((ph - 0.60) / 0.40, 0, 1)
                    target[1] += -travel + speed * cycle * (ph - 0.30 - smooth(swing))
                    target[2] += 0.16 * h * np.sin(np.pi * swing) ** 2
                elif name == "jump_attack":
                    target[1] -= 0.75 * (1 + 0.15 + 0.14) * smooth((t - take) / flight)
                    target[2] += foot_lift
                solve_foot(model, data, leg, target)
            eulers.append(
                [[0.0, 0.0, 0.0]]
                + [
                    Rotation.from_euler("XYZ", data.qpos[addresses[n]])
                    .as_euler("xyz")
                    .tolist()
                    for n in bone_names[1:]
                ]
            )
            translations.append((data.qpos[:3] - root).tolist())
            quats.append([1.0, 0.0, 0.0, 0.0])
        yield (
            name,
            dict(
                fps=FPS,
                bones=bone_names,
                trans=translations,
                euler=eulers,
                root_quat=quats,
            ),
        )
