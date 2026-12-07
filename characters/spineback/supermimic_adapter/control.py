"""Shared reset and action contracts for real and imagined controller rollouts."""

import torch
from supermimic.utils.helpers import extract_action_scale_offset


def refresh_after_frame_reset(env):
    """Frame writes bypass the observation manager's cache invalidation."""
    base = env.unwrapped
    base.sim.forward()
    base.command_manager.get_term("motion").update_relative_body_poses()
    base.sim.sense()
    base.observation_manager.reset()
    base.obs_buf = base.observation_manager.compute(update_history=True)


def _clamp_output(module, inputs, output):
    return output.clamp(module.raw_action_lower, module.raw_action_upper)


def bound_actor(actor, env):
    """Bound the policy itself, so simulator and BPTT receive identical actions.

    Buffers are rebuilt from the saved recipe's environment on replay; existing
    actor checkpoint parameter names remain compatible.
    """
    limits = env.unwrapped.scene["robot"].data.joint_pos_limits[0]
    scale, offset = extract_action_scale_offset(env)
    if not torch.isfinite(limits).all() or not (scale > 0).all():
        raise ValueError(
            "Bounded control needs finite joint limits and positive scales"
        )
    actor.register_buffer(
        "raw_action_lower", (limits[:, 0] - offset) / scale, persistent=False
    )
    actor.register_buffer(
        "raw_action_upper", (limits[:, 1] - offset) / scale, persistent=False
    )
    actor.register_forward_hook(_clamp_output)


def check_simulation(state, actions, output, clip, step):
    """Reject invalid simulations rather than publishing NaN tracking averages."""
    bad = (~torch.isfinite(state)).any(-1) | (~torch.isfinite(actions)).any(-1)
    if bad.any():
        import json

        failure = {
            "status": "failed",
            "reason": "nonfinite_simulation_or_action",
            "clip": clip,
            "control_step": step,
            "invalid_trials": bad.nonzero().flatten().tolist(),
        }
        (output / "failure.json").write_text(json.dumps(failure, indent=2) + "\n")
        raise RuntimeError(f"Invalid rollout: {failure}")
