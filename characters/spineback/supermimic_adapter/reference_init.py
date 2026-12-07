"""Optional reference-pose actor initialization before model-based learning.

Supervises joint setpoints from the same training clips, without simulator
rollouts or weights from another controller. This is an experimental adapter
addition, not part of the upstream SuperMimic training recipe.
"""

import torch
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.helpers import extract_action_scale_offset


def initialize_actor(runner, steps, batch_size=256):
    actor = runner.policy_learner.actor
    rep = runner._representation
    motion = runner.motion
    device = runner.device
    count = motion.time_step_total
    frames = torch.arange(count, device=device)
    clip = torch.searchsorted(motion.motion_ends, frames, right=True)
    starts = torch.cat([motion.motion_ends.new_zeros(1), motion.motion_ends[:-1]])
    next_frames = torch.minimum(frames + 1, motion.motion_ends[clip] - 1)
    scale, offset = extract_action_scale_offset(runner.env)
    with torch.no_grad():
        full = torch.cat(
            [
                motion.root_pos_w,
                motion.root_quat_w,
                motion.joint_pos,
                motion.root_lin_vel_w,
                motion.root_ang_vel_w,
                motion.joint_vel,
            ],
            dim=-1,
        )
        state, aux = rep.represent(full), rep.extract_aux_state(full)
        context = runner._sim_context.read(runner.env.unwrapped)[:1].expand(count, -1)
        sensor = rep.compute_actor_sensor(
            state,
            context,
            aux_state=aux,
            joint_state=rep.joint_state(state),
            last_action=(motion.joint_pos - offset) / scale,
        )
        indices = torch.maximum(
            frames[:, None]
            + torch.arange(1 - runner.cfg.history_length, 1, device=device),
            starts[clip, None],
        )
        goals = {
            s.name: s.extract_training_goal(motion, frames, aux)
            for s in actor.task_specs
            if runner.cfg.slot_mix.get(s.name, 0) > 0
        }
        inputs = build_actor_obs_td(goals, sensor[indices])
        targets = (motion.joint_pos[next_frames] - offset) / scale
        actor.train()
        actor.update_normalization(inputs)
        before = ((actor(inputs) - targets) * scale).square().mean().sqrt().item()
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-4)
    for _ in range(steps):
        sample = torch.randint(count, (batch_size,), device=device)
        predicted = actor(inputs[sample])
        loss = ((predicted - targets[sample]) * scale).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        after = ((actor(inputs) - targets) * scale).square().mean().sqrt().item()
    return {
        "steps": steps,
        "training_frames": count,
        "batch_size": batch_size,
        "setpoint_rmse_rad_before": before,
        "setpoint_rmse_rad_after": after,
        "note": "Training-reference pose initialization only; excludes physics compensation; not a tracking evaluation",
    }
