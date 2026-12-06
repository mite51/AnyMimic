"""Train the default controller under vertical sphere drops."""

from comparison import default as base
from comparison.drops import configure
from comparison.default import (
    agent_config,
    motion_lib_config,
    scene_lib_config,
    terrain_config,
)


def configure_robot_and_simulator(robot_cfg, simulator_cfg, args):
    base.configure_robot_and_simulator(robot_cfg, simulator_cfg, args)
    configure(simulator_cfg)


def env_config(robot_cfg, args):
    cfg = base.env_config(robot_cfg, args)
    cfg._target_ = "comparison.drops.DropEnv"
    return cfg


def apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, *args):
    base.apply_inference_overrides(robot_cfg, simulator_cfg, env_cfg, *args)
    env_cfg._target_ = "protomotions.envs.base_env.env.BaseEnv"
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
