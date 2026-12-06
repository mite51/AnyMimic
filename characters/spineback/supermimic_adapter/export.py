"""Convert trusted native references using the existing ProtoMotions Python."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from protomotions.simulator.base_simulator.simulator_state import StateConversion

CHARACTER = Path(__file__).resolve().parents[1]
ACTIONS = ("walk", "run", "stalk", "jump")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(CHARACTER / "assets/spineback.xml"))
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    manifest = {"quaternion_order": "wxyz", "clips": {}}
    for action in ACTIONS:
        source = CHARACTER / f"motions/{action}.motion"
        state = torch.load(source, weights_only=False, map_location="cpu")
        if state["state_conversion"] != StateConversion.COMMON:
            raise ValueError(
                "Expected native COMMON references (xyzw, world velocities)"
            )
        arrays = {
            "root_pos_w": state["rigid_body_pos"][:, 0].numpy(),
            "root_quat_w": state["rigid_body_rot"][:, 0, [3, 0, 1, 2]].numpy(),
            "root_lin_vel_w": state["rigid_body_vel"][:, 0].numpy(),
            "root_ang_vel_w": state["rigid_body_ang_vel"][:, 0].numpy(),
            "joint_pos": state["dof_pos"].numpy(),
            "joint_vel": state["dof_vel"].numpy(),
        }
        if any(not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError(f"Nonfinite reference in {action}")
        # Validate every frame against the native world-space body positions.
        data = mujoco.MjData(model)
        max_error = 0.0
        for frame in range(len(arrays["joint_pos"])):
            data.qpos[:] = np.r_[
                arrays["root_pos_w"][frame],
                arrays["root_quat_w"][frame],
                arrays["joint_pos"][frame],
            ]
            mujoco.mj_forward(model, data)
            max_error = max(
                max_error,
                float(
                    np.abs(data.xpos[1:] - state["rigid_body_pos"][frame].numpy()).max()
                ),
            )
        if max_error > 2e-4:
            raise ValueError(f"{action}: FK mismatch {max_error}")
        target = args.out / f"{action}.npz"
        np.savez(target, **arrays, fps=state["fps"], joint_names=joint_names)
        manifest["clips"][action] = {
            "frames": len(arrays["joint_pos"]),
            "fps": state["fps"],
            "max_fk_error_m": max_error,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "export_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
