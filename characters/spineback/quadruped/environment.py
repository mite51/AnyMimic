"""Learn joint-target corrections around the next reference pose."""

import json
from pathlib import Path

import numpy as np
import torch
from protomotions.envs.base_env.env import BaseEnv


class SpinebackEnv(BaseEnv):
    def _load_drives(self, action):
        names = list(json.loads(Path("character.json").read_text())["motions"])
        offsets = [
            torch.from_numpy(np.load(f"motions/{name}_drive.npy")) for name in names
        ]
        self._drive_lengths = torch.tensor(
            [len(x) for x in offsets], device=action.device
        )
        self._drive_targets = torch.nn.utils.rnn.pad_sequence(
            offsets, batch_first=True
        ).to(action)

    def _process_action(self, action, context):
        if not hasattr(self, "_drive_targets"):
            self._load_drives(action)
        params = self.config.action_config
        target = context.mimic.future_dof_pos[:, 0]
        ids = self.motion_manager.motion_ids
        t = self.motion_manager.motion_times
        frames = (t * 30).round().long().clamp(min=0)
        feed = self._drive_targets[
            ids, torch.minimum(frames, self._drive_lengths[ids] - 1)
        ]
        servo = (target + 0.7 * action.tanh()).clamp(
            params["lower"].to(action), params["upper"].to(action)
        )
        return {"processed_action": servo + feed}

    def step(self, action):
        result = super().step(action)
        if getattr(self, "_show_anymove_skin", None) is None:
            import os

            self._show_anymove_skin = (
                not self.simulator.headless and os.environ.get("SPINE_LIVE_SKIN") == "1"
            )
        if self._show_anymove_skin:
            state = self.simulator.get_bodies_state()
            if not hasattr(self, "_display_skin"):
                import omni.usd
                import numpy as np
                from quadruped.skin import LiveSkin

                self._display_skin = LiveSkin(
                    omni.usd.get_context().get_stage(),
                    self.robot_config.kinematic_info.body_names,
                )
                view = getattr(self.simulator, "_perspective_view", None)
                if view is not None:
                    root = state.rigid_body_pos[0, 0].cpu().numpy()
                    view.set_camera_view(
                        root + np.array([7, -5, 2.1]), root + np.array([0, 0, 0.3])
                    )
            self._display_skin.update(
                state.rigid_body_pos[0].cpu().numpy(),
                state.rigid_body_rot[0].cpu().numpy(),
            )
        return result
