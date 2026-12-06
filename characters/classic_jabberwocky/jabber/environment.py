"""Learn joint-target corrections around the next reference pose."""

import os
import json
from pathlib import Path

import numpy as np
import torch
from protomotions.envs.base_env.env import BaseEnv


class JabberEnv(BaseEnv):
    def _load_drives(self, action):
        names = list(json.loads(Path("character.json").read_text())["motions"])
        self._motion_index = {name: i for i, name in enumerate(names)}
        offsets = [
            torch.from_numpy(np.load(f"motions/{name}_drive.npy")) for name in names
        ]
        self._drive_lengths = torch.tensor(
            [len(x) for x in offsets], device=action.device
        )
        self._drive_targets = torch.nn.utils.rnn.pad_sequence(
            offsets, batch_first=True
        ).to(action)
        playback = any(
            os.environ.get(k)
            for k in ("JABBER_SCORE", "JABBER_LIVE_SKIN", "JABBER_MOVE")
        )
        if playback:
            from jabber.balance import FootPlacement
            from jabber.jump import JumpDrive
            from jabber.whip import WhipDrive

            self._foot_placement = FootPlacement(action.device)
            self._jump_drive = JumpDrive(action.device)
            self._whip_drive = WhipDrive(action.device)
            for attr, filename in [
                ("_walk_params", "foot_placement"),
                ("_jump_params", "jump_drive"),
                ("_whip_params", "tail_drive"),
            ]:
                path = Path("assets") / (filename + ".json")
                if not hasattr(self, attr) and path.is_file():
                    parameters = json.loads(path.read_text())["parameters"]
                    setattr(
                        self,
                        attr,
                        action.new_tensor(parameters).expand(len(action), -1),
                    )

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
        if hasattr(self, "_jump_params"):
            feed += (ids == self._motion_index["jump_attack"])[
                :, None
            ] * self._jump_drive.offset(t, self._jump_params)
        if hasattr(self, "_walk_params"):
            feed += (ids == self._motion_index["walk"])[
                :, None
            ] * self._foot_placement.offset(context, t, self._walk_params)
        if hasattr(self, "_whip_params"):
            feed = self._whip_drive.apply(
                feed, t, self._whip_params, ids == self._motion_index["tail_whip"]
            )
        return {"processed_action": servo + feed}

    def step(self, action):
        result = super().step(action)
        if getattr(self, "_show_anymove_skin", None) is None:
            import os

            self._show_anymove_skin = (
                not self.simulator.headless
                and os.environ.get("JABBER_LIVE_SKIN") == "1"
            )
        if self._show_anymove_skin:
            state = self.simulator.get_bodies_state()
            if not hasattr(self, "_display_skin"):
                import omni.usd
                import numpy as np
                from jabber.skin import LiveSkin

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
