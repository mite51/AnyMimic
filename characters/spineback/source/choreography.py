"""Author four character-specific references in the expanded AnyMove skeleton."""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicHermiteSpline

FPS = 30


def smooth(t):
    x = np.clip(t, 0, 1)
    return x**3 * (10 - 15 * x + 6 * x * x)


def solve_foot(model, data, leg, target):
    body, rest, orientation, qi, vi, limits = leg
    jp = np.zeros((3, model.nv))
    jr = np.zeros_like(jp)
    for _ in range(40):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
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
    h = root[2]
    legs = {}
    for side in ("L", "R"):
        for name, chain in [
            ("fpaw", ("upperarm", "forearm", "pastern", "fpaw")),
            ("hpaw", ("thigh", "shin", "hock", "hpaw")),
        ]:
            n = name + "_" + side
            body = model.body(n).id
            joint = [
                model.joint(f"{part}_{side}_{axis}").id
                for part in chain
                for axis in "xyz"
            ]
            legs[n] = (
                body,
                data.xpos[body].copy(),
                data.xmat[body].reshape(3, 3).copy(),
                model.jnt_qposadr[joint],
                model.jnt_dofadr[joint],
                model.jnt_range[joint],
            )
    neutral_y = {
        part: np.mean([legs[part + "_" + s][1][1] for s in ("L", "R")])
        for part in ("fpaw", "hpaw")
    }
    names = [b["name"] for b in bones]
    addresses = {
        n: [model.jnt_qposadr[model.joint(n + "_" + a).id] for a in "xyz"]
        for n in names[1:]
    }
    bases = {
        b["name"]: Rotation.from_matrix(np.array(b["matrix_local"])[:3, :3])
        for b in bones
    }

    def bend(n, world_axis, angle):
        axis = bases[n].inv().apply(world_axis)
        data.qpos[addresses[n]] = Rotation.from_rotvec(
            np.deg2rad(angle) * axis
        ).as_euler("XYZ")

    take, flight = 1.16, 0.61
    land = take + flight
    velocity = 9.81 * flight / 2
    launch = -0.045 * h
    rest = -0.11 * h
    curve = CubicHermiteSpline(
        [0, 0.34, 0.85, take, land, land + 0.21, land + 0.78, 3.15],
        [rest, rest, -0.36 * h, launch, launch, -0.34 * h, rest, rest],
        [0, 0, 0, velocity, -velocity, 0, 0, 0],
    )
    for name, period, cycles, speed, duty in [
        ("walk", 36, 6, 0.80, 0.68),
        ("run", 21, 9, 2.15, 0.40),
        ("stalk", 52, 4, 0.40, 0.79),
        ("jump", 0, 1, 0.0, 0.0),
    ]:
        speed *= h
        positions = []
        rotations = []
        for frame in range(period + 1 if period else 96):
            t = frame / FPS
            data.qpos[:] = model.qpos0
            phase = frame / period if period else 0.0
            travel = t * speed
            if name == "jump":
                elapsed = t - take
                air = np.clip(elapsed / flight, 0, 1)
                airborne = 0 < elapsed < flight
                dz = (
                    launch + velocity * elapsed - 4.905 * elapsed**2
                    if airborne
                    else float(curve(t))
                )
                travel = 0.9 * (
                    0.12 * smooth((t - 0.88) / 0.28)
                    + air * flight
                    + 0.11 * smooth((t - land) / 0.24)
                )
                paw_travel = 0.9 * (0.12 + flight + 0.11) * smooth(air)
                lift = (
                    dz - launch + 0.15 * h * np.sin(np.pi * air) ** 2
                    if airborne
                    else 0.0
                )
            else:
                dz = {"walk": -0.12, "run": -0.17, "stalk": -0.29}[name] * h
                dz += (
                    {"walk": 0.024, "run": 0.065, "stalk": 0.009}[name]
                    * h
                    * np.cos(4 * np.pi * (phase - 0.48))
                )
                data.qpos[0] += {"walk": 0.035, "run": 0.012, "stalk": 0.035}[
                    name
                ] * np.sin(2 * np.pi * phase)
            data.qpos[2] += dz
            data.qpos[1] -= travel
            bend(
                "neck",
                (1, 0, 0),
                18 if name == "stalk" else 4 * np.sin(2 * np.pi * phase),
            )
            bend("tail1", (1, 0, 0), 23 if name == "stalk" else 14)
            bend("tail2", (0, 0, 1), 4 * np.sin(2 * np.pi * (phase - 0.14)))
            bend("tail3", (0, 0, 1), 6 * np.sin(2 * np.pi * (phase - 0.25)))
            for foot, leg in legs.items():
                target = leg[1].copy()
                target[1] = neutral_y[foot.split("_")[0]]
                if name == "jump":
                    target[1] -= paw_travel
                    target[2] += lift
                else:
                    phases = (
                        {"hpaw_L": 0.0, "fpaw_R": 0.0, "hpaw_R": 0.5, "fpaw_L": 0.5}
                        if name == "run"
                        else {
                            "hpaw_L": 0.0,
                            "fpaw_L": 0.28,
                            "hpaw_R": 0.5,
                            "fpaw_R": 0.78,
                        }
                    )
                    ph = (phase + phases[foot]) % 1
                    swing = np.clip((ph - duty) / (1 - duty), 0, 1)
                    target[1] += -travel + speed * period / FPS * (
                        ph - 0.5 * duty - smooth(swing)
                    )
                    target[2] += (
                        {"run": 0.20, "walk": 0.125, "stalk": 0.068}[name]
                        * h
                        * np.sin(np.pi * swing) ** 2
                    )
                solve_foot(model, data, leg, target)
            positions.append((data.qpos[:3] - root).tolist())
            rotations.append(
                [[0.0, 0.0, 0.0]]
                + [
                    Rotation.from_euler("XYZ", data.qpos[addresses[n]])
                    .as_euler("xyz")
                    .tolist()
                    for n in names[1:]
                ]
            )
        # Accumulate root travel once per complete gait cycle, with no doubled seam frames.
        displacement = np.subtract(positions[-1], positions[0])
        trans = []
        eulers = []
        for i in range(cycles):
            count = len(positions) if i == cycles - 1 else len(positions) - 1
            trans.extend((np.array(positions[:count]) + i * displacement).tolist())
            eulers.extend(rotations[:count])
        yield (
            name,
            dict(
                fps=FPS,
                bones=names,
                trans=trans,
                euler=eulers,
                root_quat=[[1.0, 0.0, 0.0, 0.0]] * len(trans),
            ),
        )
