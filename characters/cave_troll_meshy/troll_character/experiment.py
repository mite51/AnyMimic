from examples.experiments.mimic import mlp
from protomotions.agents.common.config import MLPLayerConfig

terrain_config = mlp.terrain_config
scene_lib_config = mlp.scene_lib_config
motion_lib_config = mlp.motion_lib_config


def env_config(robot_cfg, args):
    cfg = mlp.env_config(robot_cfg, args)
    cfg._target_ = "troll_character.environment.TrollWalkEnv"
    cfg.action_config = {
        "lower": robot_cfg.kinematic_info.dof_limits_lower,
        "upper": robot_cfg.kinematic_info.dof_limits_upper,
    }
    from protomotions.envs.component_factories import (
        tracking_error_term_factory,
        pow_rew_factory,
    )

    cfg.termination_components["tracking_error"] = tracking_error_term_factory(
        threshold=0.85
    )
    cfg.reward_components["pow_rew"] = pow_rew_factory(weight=-2e-7, min_value=-0.15)
    cfg.ref_respawn_offset = 0.01
    cfg.motion_manager.init_start_prob = 0.15
    return cfg


def agent_config(robot_config, env_config, args):
    cfg = mlp.agent_config(robot_config, env_config, args)
    for trunk in (cfg.model.actor.mu_model, cfg.model.critic):
        trunk.layers = [MLPLayerConfig(units=256, activation="elu") for _ in range(3)]
    cfg.model.actor.actor_logstd = -1.6
    cfg.model.actor_optimizer.lr = 7e-5
    cfg.model.critic_optimizer.lr = 4e-4
    cfg.num_mini_epochs = 3
    cfg.save_last_checkpoint_every = 25
    cfg.evaluator.eval_metrics_every = None
    cfg.evaluator._target_ = "troll_character.evaluate.WalkEvaluator"
    return cfg
