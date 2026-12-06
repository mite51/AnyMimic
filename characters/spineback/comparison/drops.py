"""Training-only vertical disturbances with one physical sphere per environment."""

import math
import torch
import warp as wp
from protomotions.envs.base_env.env import BaseEnv

MASS = 1250.0
RADIUS = 0.30


def configure(sim):
    p = sim.projectile
    p.num_projectiles = 1
    p.shapes = ("sphere",)
    p.sphere_radius_range = (RADIUS, RADIUS)
    p.density = MASS / (4 * math.pi * RADIUS**3 / 3)
    p.hide_delay = 60.0


class DropEnv(BaseEnv):
    def step(self, action):
        sim = self.simulator
        sphere = sim._projectile_objects[0]
        if not hasattr(self, "_drop_tick"):
            mass = wp.to_torch(sphere.data.body_mass)
            assert torch.allclose(mass, torch.full_like(mass, MASS), rtol=1e-4)
            self._drop_tick = 0
            self._drop_count = 0
            self._air_hits = torch.zeros((), device=self.device, dtype=torch.long)
            self._pending = torch.zeros(
                self.num_envs, device=self.device, dtype=torch.bool
            )
            # Independent random stream so random release draws do not shift PPO's RNG.
            self._rng = torch.Generator(device=self.device).manual_seed(58312)
            names = self.robot_config.kinematic_info.body_names
            self._spine, self._chest = names.index("spine"), names.index("chest")
        age = self.progress_buf
        self._pending &= age != 0
        eligible = (age % 47 == 0) & (
            torch.rand(self.num_envs, device=self.device, generator=self._rng) < 0.6
        )
        ids = eligible.nonzero(as_tuple=True)[0]
        if ids.numel():
            state = self.context.current.rigid_body_pos[ids]
            target = 0.65 * state[:, self._spine] + 0.35 * state[:, self._chest]
            draws = torch.rand((len(ids), 2), device=self.device, generator=self._rng)
            height = 0.85 + 0.9 * draws[:, 0]
            target[:, 2] += height
            target[:, :2] += (
                self.context.mimic.ref_state.rigid_body_vel[ids, 0, :2]
                * (0.47 * (height / 1.75).sqrt())[:, None]
            )
            target[:, 0] += (draws[:, 1] - 0.5) * 0.30
            identity = torch.zeros((len(ids), 4), device=self.device)
            identity[:, 3] = 1.0
            zeros = torch.zeros_like(target)
            sim._set_projectile_root_states(
                torch.zeros_like(ids), target, identity, zeros, zeros, ids
            )
            sim._proj_throw_time[ids, 0] = sim._proj_sim_time[ids]
            self._pending[ids] = True
            self._drop_count += ids.numel()
        before = wp.to_torch(sphere.data.root_state_w)[:, 7:10].clone()
        before[ids] = 0
        result = super().step(action)
        raw = wp.to_torch(sphere.data.root_state_w)
        # Detect one airborne impulse per release, before the sphere reaches ground.
        dv = raw[:, 7:10] - before
        dv[:, 2] += 9.81 * self.dt
        torso = self.context.current.rigid_body_pos[:, self._spine]
        close = (raw[:, :3] - torso).norm(dim=1) < 1.4
        hit = (
            self._pending & close & (raw[:, 2] > RADIUS + 0.10) & (dv.norm(dim=1) > 0.5)
        )
        self._air_hits += hit.sum()
        self._pending &= ~hit & (raw[:, 2] > RADIUS + 0.10)
        self._drop_tick += 1
        if self._drop_tick % 32 == 0:
            print(
                f"Training drops step={self._drop_tick} releases={self._drop_count} airborne_impulses={self._air_hits.item()}",
                flush=True,
            )
        return result
