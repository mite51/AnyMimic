from comparison.v5 import (
    agent_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config,
    apply_inference_overrides,
    configure_robot_and_simulator,
)
from comparison import v5
from study.features import masked_features, pretrained_neutral_loads


def env_config(robot_cfg, args):
    cfg = v5.env_config(robot_cfg, args)
    component = cfg.observation_components["minibrain_features"]
    component.compute_func = masked_features
    component.static_params["neutral"] = pretrained_neutral_loads()
    return cfg


__all__ = [
    "agent_config",
    "env_config",
    "scene_lib_config",
    "motion_lib_config",
    "terrain_config",
    "configure_robot_and_simulator",
    "apply_inference_overrides",
]
