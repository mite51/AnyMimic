"""Learn joint-target corrections around the next reference pose."""

from protomotions.envs.base_env.env import BaseEnv


class TrollWalkEnv(BaseEnv):
    def _process_action(self, action, context):
        params = self.config.action_config
        target = context.mimic.future_dof_pos[:, 0]
        return {
            "processed_action": (target + 0.65 * action.tanh()).clamp(
                params["lower"].to(action), params["upper"].to(action)
            )
        }

    def step(self, action):
        result = super().step(action)
        if getattr(self, "_show_anymove_skin", None) is None:
            import os

            self._show_anymove_skin = (
                not self.simulator.headless and os.environ.get("TROLL_LIVE_SKIN") == "1"
            )
        if self._show_anymove_skin:
            state = self.simulator.get_bodies_state()
            if not hasattr(self, "_display_skin"):
                import omni.usd
                import numpy as np
                from troll_character.skin import LiveSkin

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
