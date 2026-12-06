"""Shared, frozen v5 reflex plus a Spineback-specific PPO main brain."""

import json
from pathlib import Path
import mujoco
import torch
from examples.experiments.mimic import smpl_hierarchical_mlp as v5
from examples.experiments.mimic.smpl_hierarchical_mlp import (
    terrain_config,
    scene_lib_config,
    motion_lib_config,
    configure_robot_and_simulator,
    apply_inference_overrides,
)


def env_config(robot_cfg, args):
    cfg = v5.env_config(robot_cfg, args)
    model = mujoco.MjModel.from_xml_path("assets/spineback.xml")
    info = robot_cfg.kinematic_info
    body_ids = [model.body(name).id for name in info.body_names]
    assert len(body_ids) == 27 and all(
        len(axes) == 3 for axes in info.hinge_axes_map.values()
    )
    masses = torch.tensor(model.body_mass[body_ids], dtype=torch.float32)
    com = torch.tensor(model.body_ipos[body_ids], dtype=torch.float32)
    drives = json.loads(Path("assets/drives.json").read_text())
    for key, mass_key in [
        ("joint_load_obs", "body_masses"),
        ("minibrain_features", "body_masses_t"),
    ]:
        params = cfg.observation_components[key].static_params
        params[mass_key] = masses
        params["body_com_offset"] = com
        assert params["include_inward_loads"]
    params = cfg.observation_components["minibrain_features"].static_params
    for key, field in [
        ("kp", "stiffness"),
        ("kd", "damping"),
        ("effort_limit", "effort_limit"),
    ]:
        params[key] = torch.tensor(
            [drives[name][field] for name in info.dof_names], dtype=torch.float32
        ).reshape(26, 3)
    # Neither base v5 policy head consumes the optional combat observations.
    cfg.observation_components.pop("collision_primitives")
    cfg.observation_components.pop("stamina_obs")
    return cfg


def agent_config(robot_config, env_config, args):
    args.minibrain_checkpoint = "comparison/spineback_minibrain_v5.pt"
    cfg = v5.agent_config(robot_config, env_config, args)
    # The upstream optional edge-case logger writes SMPL-specific diagnostics.
    cfg.edge_case_collector_config.enabled = False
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
