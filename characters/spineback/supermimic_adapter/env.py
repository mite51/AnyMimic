"""Spineback task for the pinned official SuperMimic/mjlab runtime."""

import json
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from supermimic.tasks.env_cfgs import gencoord_env_cfg

CHARACTER = Path(__file__).resolve().parents[1]
FEET = ("fpaw_L", "fpaw_R", "hpaw_L", "hpaw_R")


def get_spec():
    spec = mujoco.MjSpec.from_file(str(CHARACTER / "assets/spineback.xml"))
    # mjlab installs position servos with the calibrated gains below.
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    pelvis = spec.body("pelvis")
    site = pelvis.add_site(name="imu", size=[0.01, 0.01, 0.01])
    spec.add_sensor(
        name="imu_ang_vel",
        type=mujoco.mjtSensor.mjSENS_GYRO,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=site.name,
    )
    spec.add_sensor(
        name="imu_lin_vel",
        type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=site.name,
    )
    return spec


def env_cfg(
    motion_files,
    play=False,
    recipe="legacy",
    solver_iterations=10,
    physics_substeps=4,
    line_search_iterations=20,
):
    if recipe not in {"legacy", "spineback-v2"}:
        raise ValueError(f"Unknown training recipe: {recipe}")
    cfg = gencoord_env_cfg(play=play)
    drives = json.loads((CHARACTER / "assets/drives.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(CHARACTER / "assets/spineback.xml"))
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=d["stiffness"],
            damping=d["damping"],
            effort_limit=d["effort_limit"],
            armature=d["armature"],
        )
        for name, d in drives.items()
    )
    cfg.scene.entities = {
        "robot": EntityCfg(
            spec_fn=get_spec,
            init_state=EntityCfg.InitialStateCfg(
                pos=tuple(model.qpos0[:3]), joint_pos={".*": 0.0}, joint_vel={".*": 0.0}
            ),
            articulation=EntityArticulationInfoCfg(
                actuators=actuators, soft_joint_pos_limit_factor=0.9
            ),
            collisions=(
                CollisionCfg(
                    geom_names_expr=(".*_collision",),
                    contype=0,
                    conaffinity=1,
                    condim=3,
                    priority=0,
                ),
            ),
        )
    }
    cfg.scene.sensors = ()
    # Effort/stiffness scaling assumes low-gain robot servos. On this stiff rig
    # it makes reference setpoints require raw outputs up to 83, with an
    # action-change penalty larger than the entire tracking reward. V2 uses
    # radians as action units; calibrated gains and torque ceilings are retained.
    cfg.actions["joint_pos"].scale = {
        name: (
            1.0
            if recipe == "spineback-v2"
            else 0.25 * d["effort_limit"] / d["stiffness"]
        )
        for name, d in drives.items()
    }
    motion = cfg.commands["motion"]
    motion.anchor_body_name = "pelvis"
    motion.body_names = tuple(model.body(i).name for i in range(1, model.nbody))
    motion.motion_file = [str(p) for p in motion_files]
    motion.sampling_mode = "uniform" if not play else "start"
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
        f"{name}_collision" for name in FEET
    )
    cfg.events["base_com"].params["asset_cfg"].body_names = ("chest",)
    cfg.viewer.body_name = "pelvis"
    cfg.viewer.distance = 7.0
    cfg.sim.mujoco.timestep = 1 / (30 * physics_substeps)
    cfg.decimation = physics_substeps
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 1024
    cfg.sim.mujoco.iterations = solver_iterations
    cfg.sim.mujoco.ls_iterations = line_search_iterations
    return cfg
