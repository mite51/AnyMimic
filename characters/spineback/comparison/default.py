"""Stock ProtoMotions Mimic controller on the external Spineback rig."""

from examples.experiments.mimic.mlp import (
    agent_config,
    apply_inference_overrides,
    configure_robot_and_simulator,
    env_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config,
)

__all__ = [
    "agent_config",
    "env_config",
    "scene_lib_config",
    "motion_lib_config",
    "terrain_config",
    "configure_robot_and_simulator",
    "apply_inference_overrides",
]
