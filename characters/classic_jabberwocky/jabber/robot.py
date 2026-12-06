import json
from pathlib import Path

from protomotions.components.pose_lib import ControlInfo
from protomotions.robot_configs.base import (
    RobotConfig,
    RobotAssetConfig,
    ControlConfig,
    SimulatorParams,
)
from protomotions.simulator.isaaclab.config import IsaacLabSimParams


def build():
    feet = [side + suffix for suffix in ("_L", "_R") for side in ("foot", "toe")]
    control = json.loads(Path("assets/drives.json").read_text())
    return RobotConfig(
        asset=RobotAssetConfig(
            asset_root="assets", asset_file_name="jabber.xml", self_collisions=False
        ),
        semantic_forward_axis_xy=(0.0, -1.0),
        default_root_height=1.08,
        common_naming_to_robot_body_names={
            "all_left_foot_bodies": ["foot_L", "toe_L"],
            "all_right_foot_bodies": ["foot_R", "toe_R"],
            "all_left_hand_bodies": ["hand_L"],
            "all_right_hand_bodies": ["hand_R"],
            "head_body_name": ["head"],
            "torso_body_name": ["chest"],
        },
        contact_bodies=feet,
        non_termination_contact_bodies=feet,
        control=ControlConfig(
            override_control_info={k: ControlInfo(**v) for k, v in control.items()}
        ),
        simulation_params=SimulatorParams(
            isaaclab=IsaacLabSimParams(fps=120, decimation=4)
        ),
    )
