"""Validate the installed task and converted references without training."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.tasks.tracking.mdp.commands import MotionLoader
from mjlab.utils.forward_kinematics import ForwardKinematics

from supermimic_adapter.env import CHARACTER, env_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recipe", choices=("legacy", "spineback-v2"), default="legacy"
    )
    parser.add_argument("--solver-iterations", type=int, default=10)
    parser.add_argument("--physics-substeps", type=int, default=4)
    parser.add_argument("--line-search-iterations", type=int, default=20)
    args = parser.parse_args()
    files = [args.motions / f"{a}.npz" for a in ("walk", "run", "stalk", "jump")]
    cfg = env_cfg(
        files,
        recipe=args.recipe,
        solver_iterations=args.solver_iterations,
        physics_substeps=args.physics_substeps,
        line_search_iterations=args.line_search_iterations,
    )
    model = Entity(cfg.scene.entities["robot"]).spec.compile()
    assert (model.nq, model.nv, model.nu) == (85, 84, 78)
    drives = json.loads((CHARACTER / "assets/drives.json").read_text())
    for actuator in range(model.nu):
        joint = int(model.actuator_trnid[actuator, 0])
        drive = drives[model.joint(joint).name]
        np.testing.assert_allclose(
            model.actuator_gainprm[actuator, 0], drive["stiffness"]
        )
        np.testing.assert_allclose(
            -model.actuator_biasprm[actuator, 2], drive["damping"]
        )
        np.testing.assert_allclose(
            model.actuator_forcerange[actuator],
            [-drive["effort_limit"], drive["effort_limit"]],
        )
        np.testing.assert_allclose(
            model.dof_armature[model.jnt_dofadr[joint]], drive["armature"]
        )
    fk = ForwardKinematics(
        model,
        torch.arange(1, model.nbody),
        torch.tensor(model.jnt_qposadr[1:]),
        torch.arange(model.nbody - 1),
    )
    motion = MotionLoader([str(f) for f in files], fk)
    frames = torch.arange(motion.time_step_total)
    pos, quat, vel, angvel = motion.body_state(frames)
    assert all(torch.isfinite(t).all() for t in (pos, quat, vel, angvel))
    assert torch.allclose(quat.norm(dim=-1), torch.ones_like(quat[..., 0]), atol=2e-5)
    assert motion.joint_pos.shape[1] == model.nu
    assert motion.fps == 30 and cfg.decimation * cfg.sim.mujoco.timestep == 1 / 30
    # A swapped quaternion convention corrupts the root even if the joint count fits.
    assert torch.allclose(pos[:, 0], motion.root_pos_w, atol=2e-5)
    assert torch.allclose(quat[:, 0], motion.root_quat_w, atol=2e-5)
    data = mujoco.MjData(model)
    max_fk_error = 0.0
    for frame in range(motion.time_step_total):
        data.qpos[:] = np.r_[
            motion.root_pos_w[frame], motion.root_quat_w[frame], motion.joint_pos[frame]
        ]
        mujoco.mj_forward(model, data)
        max_fk_error = max(
            max_fk_error, float(np.abs(pos[frame].numpy() - data.xpos[1:]).max())
        )
    assert max_fk_error < 2e-4, max_fk_error
    native = json.loads((args.motions / "manifest.json").read_text())
    result = {
        "status": "passed",
        "recipe": args.recipe,
        "solver_iterations": args.solver_iterations,
        "line_search_iterations": args.line_search_iterations,
        "bodies": model.nbody - 1,
        "joints": model.nu,
        "mass_kg": float(model.body_mass.sum()),
        "frames": motion.time_step_total,
        "clips": motion.motion_names,
        "physics_hz": round(1 / cfg.sim.mujoco.timestep),
        "control_hz": 30,
        "native_reference_check": native,
        "packages": {
            p: importlib.metadata.version(p)
            for p in (
                "supermimic",
                "mjlab",
                "torch",
                "mujoco-core",
                "mujoco-warp",
                "warp-lang",
            )
        },
        "comparison_eligible": False,
        "differentiable_fk_max_error_m": max_fk_error,
        "actuator_calibration": "passed: stiffness, damping, effort and armature for all 78 hinges",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
