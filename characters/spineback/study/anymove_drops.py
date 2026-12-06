from quadruped import experiment as base
from quadruped.experiment import (
    agent_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config,
)
from comparison.drops import DropEnv, configure
from quadruped.environment import SpinebackEnv


class ResidualDropEnv(DropEnv, SpinebackEnv):
    """Use the original residual/feedforward action processing inside the drop environment."""


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    configure(simulator_cfg)


def env_config(robot_cfg, args):
    cfg = base.env_config(robot_cfg, args)
    cfg._target_ = "study.anymove_drops.ResidualDropEnv"
    return cfg


def apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, *args):
    env_cfg._target_ = "quadruped.environment.SpinebackEnv"
    simulator_cfg.projectile.num_projectiles = 0


__all__ = [
    "agent_config",
    "env_config",
    "scene_lib_config",
    "motion_lib_config",
    "terrain_config",
    "configure_robot_and_simulator",
    "apply_inference_overrides",
]
