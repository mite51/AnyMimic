"""Calibrate the compiled SI rig on a ground plane with torque-limited PD."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


def main():
    xml = ET.parse("assets/spineback.xml")
    ET.SubElement(
        xml.find("worldbody"),
        "geom",
        name="ground",
        type="plane",
        size="0 0 .1",
        friction="1 .005 .0001",
    )
    # Use the same self-contact setting as the training scene.
    for g in xml.findall(".//body/geom"):
        g.set("contype", "2")
        g.set("conaffinity", "1")
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(xml.getroot(), encoding="unicode")
    )
    drives = json.loads(Path("assets/drives.json").read_text())
    # Actuator declarations and traversal order can differ.
    ids = model.actuator_trnid[:, 0]
    qi, vi = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    settings = [drives[model.joint(i).name] for i in ids]
    kp, kd, cap = [
        np.array([d[key] for d in settings])
        for key in ("stiffness", "damping", "effort_limit")
    ]
    data = mujoco.MjData(model)
    data.qpos[2] += 0.15
    initial = data.qpos[2]
    for _ in range(240):
        mujoco.mj_step(model, data)
    passive_drop = initial - data.qpos[2]
    data = mujoco.MjData(model)
    idx = [model.joint(i).name for i in ids].index("forearm_L_x")
    target = np.zeros(len(ids))
    target[idx] = -0.3
    # Explicit torque integration needs a finer step than the implicit PhysX servo.
    model.opt.timestep = 1 / 960
    response = []
    for _ in range(round(0.5 / model.opt.timestep)):
        data.ctrl[:] = np.clip(
            kp * (target - data.qpos[qi]) - kd * data.qvel[vi], -cap, cap
        )
        mujoco.mj_step(model, data)
        response.append(float(data.qpos[qi[idx]]))
    data.ctrl[:] = cap * 10
    mujoco.mj_forward(model, data)
    ratio = np.abs(data.actuator_force) / cap
    assert np.isfinite(data.qpos).all() and np.allclose(ratio, 1)
    assert np.all(model.body_inertia[1:] > 0) and passive_drop > 0.1
    report = dict(
        compiled_mass_kg=float(model.body_mass.sum()),
        driven_dofs=model.nu,
        free_root=bool(model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE),
        drop_after_one_second_m=float(passive_drop),
        stance_root_z_at_half_second_m=float(data.qpos[2]),
        explicit_pd_timestep_s=float(model.opt.timestep),
        elbow_target_rad=-0.3,
        elbow_at_half_second_rad=response[-1],
        maximum_actuator_force_to_limit=float(ratio.max()),
    )
    Path("reports/calibration.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
