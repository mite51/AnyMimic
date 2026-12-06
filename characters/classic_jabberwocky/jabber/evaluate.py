"""Run each action from the ground without resetting or repositioning its free pelvis."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from protomotions.agents.evaluators.mimic_evaluator import MimicEvaluator


class ActionEvaluator(MimicEvaluator):
    def _update_motion_sampling_weights(self):
        if self.config.eval_metrics_every is not None:
            super()._update_motion_sampling_weights()

    @torch.no_grad()
    def simple_test_policy(self, collect_metrics=False):
        record = bool(os.environ.get("JABBER_SCORE"))
        if (
            not record
            and "JABBER_LIVE_SKIN" not in os.environ
            and not os.environ.get("JABBER_MOVE")
        ):
            return super().simple_test_policy(collect_metrics)
        from jabber.metrics import measure

        env = self.env
        self.agent.eval()
        names = list(json.loads(Path("character.json").read_text())["motions"])
        moves = [os.environ["JABBER_MOVE"]] if os.environ.get("JABBER_MOVE") else names
        folder = Path(os.environ.get("JABBER_OUT", "reports/physics"))
        if record:
            folder.mkdir(parents=True, exist_ok=True)
        if os.environ.get("JABBER_TUNE") == "tail":
            from jabber.whip import tune

            return tune(self, folder)
        if os.environ.get("JABBER_TUNE") == "walk":
            from jabber.balance import tune

            return tune(self, folder)
        if os.environ.get("JABBER_TUNE"):
            from jabber.jump import tune

            return tune(self, folder)
        body_names = env.robot_config.kinematic_info.body_names
        for name in moves:
            motion = names.index(name)
            env.motion_manager.motion_ids.fill_(motion)
            starts = np.linspace(0.0, 0.10, env.num_envs)
            if name == "walk":
                starts = np.linspace(0.0, 1.35, env.num_envs)
            env.motion_manager.motion_times.copy_(
                torch.tensor(starts, device=env.device)
            )
            obs, _ = env.reset(disable_motion_resample=True, sample_flat=True)
            seconds = float(
                env.motion_lib.get_motion_length(env.motion_manager.motion_ids)[0]
            )
            count = min(
                int((seconds - starts[-1]) / env.dt) - 2,
                390 if name == "walk" else 10000,
            )
            trace = {k: [] for k in ("pos", "rot", "ref", "contacts", "done")}
            for step in range(count):
                self.agent.pre_collect_step(step)
                td = self.agent.obs_dict_to_tensordict(
                    self.agent.add_agent_info_to_obs(obs)
                )
                action = self._policy_action(td)
                obs, _, done, _, _ = env.step(action)
                if not record:
                    continue
                state = env.simulator.get_robot_state()
                for k, v in [
                    ("pos", state.rigid_body_pos),
                    ("rot", state.rigid_body_rot),
                    ("ref", env.context.mimic.ref_state.rigid_body_pos),
                    ("contacts", state.rigid_body_contacts),
                    ("done", done),
                ]:
                    trace[k].append(v.cpu().numpy().copy())
            if not record:
                print(
                    f"Played {name} for {count * env.dt:.2f} simulated seconds",
                    flush=True,
                )
                continue
            trace = {k: np.asarray(v) for k, v in trace.items()}
            trace.update(body_names=body_names, dt=env.dt, starts=starts)
            np.savez_compressed(folder / (name + ".npz"), **trace)
            records = measure(name, trace)
            (folder / (name + ".json")).write_text(json.dumps(records, indent=2))
            print(f"{name}: recorded {count} frames, {env.num_envs} trials", flush=True)
