"""Distribute inverse-dynamics loads to touching soles and drive only the hinge joints."""

import itertools
import json
from pathlib import Path

import mujoco
import numpy as np


def feedforward(name, model):
    positions = np.load(f"source/{name}_qpos.npy")
    fps = 30
    dt = 1 / fps
    velocity = np.zeros((len(positions), model.nv))
    for i in range(len(positions) - 1):
        mujoco.mj_differentiatePos(
            model, velocity[i], dt, positions[i], positions[i + 1]
        )
    velocity[-1] = velocity[-2]
    velocity[1:] = (velocity[:-1] + velocity[1:]) / 2
    acceleration = np.gradient(velocity, dt, axis=0)
    drive = json.loads(Path("assets/drives.json").read_text())
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    kp, kd, caps = [
        np.array([drive[j][key] for j in joints])
        for key in ("stiffness", "damping", "effort_limit")
    ]
    signs = np.array(list(itertools.product((-1, 1), repeat=3)))
    soles = [
        model.geom(f"{part}_{side}_collision").id
        for side in ("L", "R")
        for part in ("fpaw", "hpaw")
    ]
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    data = mujoco.MjData(model)
    offsets = []
    for q, v, a in zip(positions, velocity, acceleration):
        data.qpos[:], data.qvel[:], data.qacc[:] = q, v, a
        mujoco.mj_inverse(model, data)
        torque = data.qfrc_inverse.copy()
        points = []
        for geom in soles:
            corners = (signs * model.geom_size[geom]) @ data.geom_xmat[geom].reshape(
                3, 3
            ).T + data.geom_xpos[geom]
            if corners[:, 2].min() < 0.023:
                points.append(
                    (geom, corners[corners[:, 2] < corners[:, 2].min() + 0.018].mean(0))
                )
        if points:
            blocks = []
            for geom, point in points:
                jac = np.zeros((3, model.nv))
                angular = np.zeros_like(jac)
                mujoco.mj_jac(model, data, jac, angular, point, model.geom_bodyid[geom])
                blocks.extend((jac.T, 0.08 * angular.T))
            mat = np.hstack(blocks)
            forces = np.linalg.lstsq(mat[:6], torque[:6], rcond=0.002)[0]
            torque -= mat @ forces
        offsets.append(
            np.clip(
                (np.clip(torque[6:], -caps, caps) + kd * v[6:]) / kp - dt * v[6:],
                -0.85,
                0.85,
            )
        )
    np.save(f"motions/{name}_drive.npy", np.asarray(offsets, dtype=np.float32))
