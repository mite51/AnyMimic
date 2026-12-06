"""Build the portable troll MJCF and ProtoMotions reference library from source/."""

import hashlib
import itertools
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from protomotions.components.pose_lib import (
    compute_cartesian_velocity,
    extract_kinematic_info,
    extract_transforms_from_qpos,
    fk_from_transforms_with_velocities,
)

ROOT = Path(__file__).resolve().parent
PITCH = 0.04
DENSITY = 985.0
XML = Path("assets/troll.xml")


def vec(values):
    return " ".join(f"{x:.9g}" for x in np.ravel(values))


def quat(matrix):
    return Rotation.from_matrix(matrix).as_quat(scalar_first=True)


def make_model(bones):
    skin = np.load("source/skin.npz")
    vertices = skin["vertices"]
    surface = trimesh.Trimesh(vertices=vertices, faces=skin["faces"], process=False)
    points = surface.voxelized(PITCH).fill().points
    valid = skin["owner"] >= 0
    closest = cKDTree(vertices[valid]).query(points)[1]
    owner = skin["owner"][valid][closest]
    mass_per_voxel = DENSITY * PITCH**3
    total_mass = mass_per_voxel * len(points)
    frames = [np.array(b["matrix_local"]) for b in bones]
    frames[0] = frames[0].copy()
    frames[0][:3, :3] = np.eye(3)
    model = ET.Element("mujoco", model="meshy_cave_troll")
    ET.SubElement(model, "compiler", angle="radian", inertiafromgeom="false")
    ET.SubElement(model, "option", timestep="0.00416666667", integrator="implicitfast")
    world = ET.SubElement(model, "worldbody")
    actuators = ET.SubElement(model, "actuator")
    elements = []
    drives = {}
    stats = {}
    subtrees = [{i} for i in range(len(bones))]
    for i in reversed(range(1, len(bones))):
        subtrees[bones[i]["parent"]].update(subtrees[i])
    for i, (bone, frame) in enumerate(zip(bones, frames)):
        name = bone["name"]
        parent = bone["parent"]
        local = np.linalg.solve(frames[parent], frame) if i else frame
        body = ET.SubElement(
            elements[parent] if i else world,
            "body",
            name=name,
            pos=vec(local[:3, 3]),
            quat=vec(quat(local[:3, :3])),
        )
        elements.append(body)
        origin, basis = frame[:3, 3], frame[:3, :3]
        cloud = (points[owner == i] - origin) @ basis
        center = cloud.mean(0)
        mass = len(cloud) * mass_per_voxel
        covariance = np.cov(cloud.T, bias=True) + np.eye(3) * PITCH**2 / 12
        inertia = mass * (np.trace(covariance) * np.eye(3) - covariance)
        moments, orientation = np.linalg.eigh(inertia)
        orientation[:, 2] = np.cross(orientation[:, 0], orientation[:, 1])
        ET.SubElement(
            body,
            "inertial",
            pos=vec(center),
            mass=vec([mass]),
            quat=vec(quat(orientation)),
            diaginertia=vec(moments),
        )
        stats[name] = dict(
            mass_kg=mass, com_local_m=center.tolist(), principal_kg_m2=moments.tolist()
        )
        if i == 0:
            ET.SubElement(body, "freejoint", name="root")
        else:
            subtree = (points[np.isin(owner, list(subtrees[i]))] - origin) @ basis
            leg = name.split("_")[0] in {"thigh", "shin", "foot", "toe"}
            for axis, unit, limits in zip("xyz", np.eye(3), bone["limits_deg"]):
                distance = np.linalg.norm(np.cross(subtree, unit), axis=1)
                gravity_moment = mass_per_voxel * 9.81 * distance.sum()
                support_arm = {"thigh": 0.23, "shin": 0.16, "foot": 0.11, "toe": 0.028}
                support = (
                    total_mass * 9.81 * support_arm[name.split("_")[0]] if leg else 0
                )
                limit = max(25, 2.4 * max(gravity_moment, support))
                effective = max(
                    0.18, mass_per_voxel * np.square(distance).sum(), support / 35
                )
                kp = max(2.5 * limit, effective * 12**2)
                kd = 2 * 0.9 * np.sqrt(kp * effective)
                joint = f"{name}_{axis}"
                drives[joint] = dict(
                    stiffness=kp,
                    damping=kd,
                    effort_limit=limit,
                    velocity_limit=18.0,
                    armature=max(0.03, effective * 0.035),
                )
                ET.SubElement(
                    body,
                    "joint",
                    name=joint,
                    type="hinge",
                    axis=vec(unit),
                    limited="true",
                    range=vec(np.deg2rad(limits)),
                    armature=vec([drives[joint]["armature"]]),
                )
                ET.SubElement(
                    actuators,
                    "motor",
                    name=joint,
                    joint=joint,
                    gear="1",
                    forcelimited="true",
                    forcerange=vec([-limit, limit]),
                )
        geom = dict(
            name=f"{name}_collision",
            friction="1.0 0.005 0.0001",
            rgba="0.27 0.39 0.32 1",
        )
        owned = vertices[skin["owner"] == i]
        if name.startswith(("foot_", "toe_")):
            low, high = np.percentile(owned, [5, 95], axis=0)
            low[2] = 0.006
            high[2] = min(high[2], 0.18 if name.startswith("foot") else 0.11)
            geom.update(
                type="box",
                size=vec((high - low) / 2),
                pos=vec(((high + low) / 2 - origin) @ basis),
                quat=vec(quat(basis.T)),
            )
        else:
            # Clip radii at joint neighborhoods where multiple weighted limbs meet.
            local_surface = (owned - origin) @ basis
            length = bone["length"]
            direction = np.array(bone["matrix_local"])[:3, 1] @ basis
            radial = local_surface - np.outer(local_surface @ direction, direction)
            radius = np.clip(
                np.percentile(np.linalg.norm(radial, axis=1), 48), 0.07, 0.45
            )
            start = direction * min(0.65 * radius, 0.40 * length)
            end = direction * (length - min(0.65 * radius, 0.40 * length))
            geom.update(
                type="capsule", fromto=vec(np.r_[start, end]), size=vec([radius])
            )
        ET.SubElement(body, "geom", **geom)
    ET.indent(model)
    ET.ElementTree(model).write(XML, encoding="unicode")
    Path("assets/drives.json").write_text(json.dumps(drives, indent=2))
    Path("reports/inertials.json").write_text(
        json.dumps(
            dict(
                density_kg_m3=DENSITY,
                voxel_pitch_m=PITCH,
                mass_kg=total_mass,
                center_of_mass_m=points.mean(0).tolist(),
                links=stats,
            ),
            indent=2,
        )
    )
    print(f"Voxel mass {total_mass:.1f} kg, {len(drives)} driven hinges")


def convert(clip, file, repeats, bones, kin, model):
    basis = Rotation.from_matrix(np.array(bones[0]["matrix_local"])[:3, :3])
    root = np.array(clip["trans"]) + np.array(bones[0]["matrix_local"])[:3, 3]
    rotation = (
        basis * Rotation.from_quat(clip["root_quat"], scalar_first=True) * basis.inv()
    )
    euler = np.array(clip["euler"])
    values = {}
    for index, name in enumerate(clip["bones"][1:], 1):
        # Blender's XYZ (extrinsic) and the MJCF's sequential local hinges differ.
        angles = Rotation.from_euler("xyz", euler[:, index]).as_euler("XYZ")
        values.update({f"{name}_{axis}": col for axis, col in zip("xyz", angles.T)})
    angles = np.stack([values[key] for key in kin.dof_names], axis=1)
    qpos = np.column_stack((root, rotation.as_quat(scalar_first=True), angles))
    if repeats > 1:
        travel = root[-1, :2] - root[0, :2]
        pieces = []
        for k in range(repeats):
            piece = qpos[:-1].copy() if k < repeats - 1 else qpos.copy()
            piece[:, :2] += k * travel
            pieces.append(piece)
        qpos = np.concatenate(pieces)
    # Set support height from actual foot collider corners. Keep flight when
    # both feet lift, so only walking and standing receive per-frame correction.
    feet = [n for n in kin.body_names if n.startswith(("foot_", "toe_"))]
    corners = np.array(list(itertools.product((-1, 1), repeat=3)))
    data = mujoco.MjData(model)
    soles = []
    sim_pos = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        sim_pos.append(data.xpos[1:].copy())
        lowest = []
        for n in feet:
            geom = model.geom(n + "_collision").id
            p = (corners * model.geom_size[geom]) @ data.geom_xmat[geom].reshape(
                3, 3
            ).T + data.geom_xpos[geom]
            lowest.append(p[:, 2].min())
        soles.append(lowest)
    soles = np.array(soles)
    floor = (
        soles.min(axis=1)
        if file in ("walk", "stand")
        else np.percentile(soles.min(axis=1), 8)
    )
    qpos[:, 2] -= floor
    soles -= np.asarray(floor).reshape(-1, 1)
    q = torch.from_numpy(qpos).float()
    pos, rotations = extract_transforms_from_qpos(kin, q)
    fps = int(clip["fps"])
    state = fk_from_transforms_with_velocities(kin, pos, rotations, fps)
    expected = np.array(sim_pos)
    expected[:, :, 2] -= np.asarray(floor).reshape(-1, 1)
    assert np.max(np.abs(expected - state.rigid_body_pos.numpy())) < 2e-4
    state.dof_pos = q[:, 7:]
    state.dof_vel = compute_cartesian_velocity(state.dof_pos[:, None], fps).squeeze(1)
    state.rigid_body_contacts = torch.zeros((len(q), kin.num_bodies), dtype=torch.bool)
    for j, name in enumerate(feet):
        idx = kin.body_names.index(name)
        speed = state.rigid_body_vel[:, idx, :2].norm(dim=1)
        state.rigid_body_contacts[:, idx] = (torch.from_numpy(soles[:, j]) < 0.055) & (
            speed < 1.1
        )
    if file == "walk":
        ordered = [kin.body_names.index(name) for name in clip["bones"]]
        heads = state.rigid_body_pos[: len(root), ordered]
        np.save("reports/walk_bone_heads.npy", (heads - heads[:, :1]).numpy())
    violations = torch.maximum(
        kin.dof_limits_lower - state.dof_pos, state.dof_pos - kin.dof_limits_upper
    ).clamp_min(0)
    torch.save(state.to_dict(), f"motions/{file}.motion")
    return dict(
        frames=len(q),
        fps=fps,
        duration_s=(len(q) - 1) / fps,
        cycles=repeats,
        max_limit_excess_rad=violations.max().item(),
        labeled_contact_frames=state.rigid_body_contacts.sum(0).tolist(),
    )


def main():
    os.chdir(ROOT)
    for directory in ("assets", "motions", "reports"):
        Path(directory).mkdir(exist_ok=True)
    torch.set_num_threads(1)
    bones = json.loads(Path("source/rig_info.json").read_text())["bones"]
    make_model(bones)
    kin = extract_kinematic_info(str(XML))
    model = mujoco.MjModel.from_xml_path(str(XML))
    assert kin.body_names == [model.body(i).name for i in range(1, model.nbody)]
    info = {}
    for name, source, take, cycles in (
        ("walk", "Walk_Root", "walk_s31", 14),
        ("run", "AngryRun_Root", "angry_run_s47", 4),
        ("display", "Display", "threat_display", 1),
        ("stand", "Walk_Root", "authored_rest", 1),
    ):
        path = Path(f"source/{source}.json")
        clip = json.loads(path.read_text())
        if name == "stand":
            frames = 120
            clip.update(
                trans=np.zeros((frames, 3)),
                root_quat=np.tile([1, 0, 0, 0], (frames, 1)),
                euler=np.zeros((frames, len(bones), 3)),
            )
        info[name] = convert(clip, name, cycles, bones, kin, model)
        info[name].update(
            source_take=take,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    Path("motions/walk.yaml").write_text(
        "motions:\n  - file: walk.motion\n    weight: 1.0\n"
    )
    Path("motions/heldout.yaml").write_text(
        "motions:\n  - file: run.motion\n  - file: display.motion\n"
    )
    Path("motions/library.yaml").write_text(
        "motions:\n" + "".join(f"  - file: {k}.motion\n" for k in info)
    )
    Path("character.json").write_text(
        json.dumps(
            dict(
                name="cave_troll_meshy",
                semantic_forward=[0, -1, 0],
                up=[0, 0, 1],
                units="metres",
                rig_sha256=hashlib.sha256(XML.read_bytes()).hexdigest(),
                body_names=kin.body_names,
                dof_names=kin.dof_names,
                motions=info,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
