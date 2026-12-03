"""Vectorized nominal Nero push environment for Stage 2 PPO (Baton #2).

The batched NumPy physics mirrors `env.nero_push_base_env.NeroPushBaseEnv`
(backend='numpy') step-for-step: same 20 Hz control loop, 10 x 5 ms substeps,
circle-vs-square contact, Coulomb friction, bounded planar displacement and the
frozen shared reward from `env.interface_spec.compute_shared_reward`.

It intentionally implements NO randomization and NO history stacking: Group A
is the nominal reference. Stage 3 wrappers are applied externally on top of
this nominal dynamics without touching this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from env.interface_spec import OBS_DIM, EnvSpecConfig, load_env_spec


@dataclass
class VectorEnvInfo:
    """Per-environment diagnostic arrays returned after `step`."""

    is_success: np.ndarray
    ever_success: np.ndarray
    final_position_error: np.ndarray
    completion_time_sec: np.ndarray
    completion_steps: np.ndarray


class VectorNeroPushEnv:
    """Batched CPU version of the frozen nominal pushing task."""

    def __init__(self, num_envs: int, spec: Optional[EnvSpecConfig] = None, seed: int = 0) -> None:
        self.num_envs = int(num_envs)
        self.spec = spec or load_env_spec()
        self._rng = np.random.default_rng(seed)
        s = self.spec
        self.obs_dim = OBS_DIM
        self.action_dim = 2

        self.ee_xy = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.cube_xy = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.cube_vel_xy = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.target_xy = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.last_action = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.step_count = np.zeros((self.num_envs,), dtype=np.int32)
        self.first_success_step = np.full((self.num_envs,), -1, dtype=np.int32)
        self.ever_success = np.zeros((self.num_envs,), dtype=bool)

        # Group A keeps both scales at 1.0. Stage 3 may set them externally.
        self.friction_scale = np.ones((self.num_envs,), dtype=np.float32)
        self.cube_mass_scale = np.ones((self.num_envs,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Reset & initial-layout sampling
    # ------------------------------------------------------------------
    def _sample_layouts(self, num: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.spec
        ee = np.column_stack(
            [
                self._rng.uniform(*s.init_ee_x_range, size=num),
                self._rng.uniform(*s.init_ee_y_range, size=num),
            ]
        ).astype(np.float32)
        cube = np.zeros((num, 2), dtype=np.float32)
        target = np.zeros((num, 2), dtype=np.float32)
        pending = np.arange(num)
        min_clearance = s.pusher_radius + s.cube_half_size + 0.015

        for _ in range(100):
            if pending.size == 0:
                break
            n = pending.size
            c = np.column_stack(
                [
                    self._rng.uniform(*s.init_cube_x_range, size=n),
                    self._rng.uniform(*s.init_cube_y_range, size=n),
                ]
            ).astype(np.float32)
            t = np.column_stack(
                [
                    self._rng.uniform(*s.target_x_range, size=n),
                    self._rng.uniform(*s.target_y_range, size=n),
                ]
            ).astype(np.float32)
            ok = (np.linalg.norm(c - ee[pending], axis=1) >= min_clearance) & (
                np.linalg.norm(t - c, axis=1) >= s.min_init_cube_target_dist
            )
            if ok.any():
                cube[pending[ok]] = c[ok]
                target[pending[ok]] = t[ok]
                pending = pending[~ok]

        if pending.size:
            cube[pending] = np.array([0.44, 0.0], dtype=np.float32)
            target[pending] = np.array([0.56, 0.0], dtype=np.float32)
        return ee, cube, target

    def _reset_indices(self, indices: np.ndarray) -> None:
        if indices.size == 0:
            return
        ee, cube, target = self._sample_layouts(indices.size)
        self.ee_xy[indices] = ee
        self.cube_xy[indices] = cube
        self.cube_vel_xy[indices] = 0.0
        self.target_xy[indices] = target
        self.last_action[indices] = 0.0
        self.step_count[indices] = 0
        self.first_success_step[indices] = -1
        self.ever_success[indices] = False

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_indices(np.arange(self.num_envs))
        return self._build_obs(), {"reset": True}

    # ------------------------------------------------------------------
    # Physics (batched mirror of NeroPushBaseEnv._step_numpy_physics)
    # ------------------------------------------------------------------
    def _physics(self, desired_ee_xy: np.ndarray) -> None:
        s = self.spec
        dt = s.sim_dt
        eff_mass = s.cube_mass * self.cube_mass_scale
        eff_mu = s.sliding_friction * self.friction_scale
        g = 9.81
        half = s.cube_half_size
        r_tip = s.pusher_radius
        max_sub_step = (s.max_delta_xy * 1.5) / s.substeps

        for _ in range(s.substeps):
            ee_err = desired_ee_xy - self.ee_xy
            step_norm = np.linalg.norm(ee_err, axis=1)
            factor = np.where(step_norm > max_sub_step, max_sub_step / np.maximum(step_norm, 1e-8), 1.0)
            ee_step = ee_err * factor[:, None]
            prev_ee = self.ee_xy.copy()
            self.ee_xy = self.ee_xy + ee_step
            ee_vel = (self.ee_xy - prev_ee) / dt

            rel = self.ee_xy - self.cube_xy
            closest_on_box = np.clip(rel, -half, half)
            diff = rel - closest_on_box
            dist = np.linalg.norm(diff, axis=1)
            contact = dist < r_tip

            safe_dist = np.maximum(dist, 1e-6)
            normal = diff / safe_dist[:, None]
            # Deep-overlap fallback along the dominant axis (same as stage 1).
            degenerate = dist <= 1e-6
            if degenerate.any():
                idx = np.flatnonzero(degenerate)
                rel_d = rel[idx]
                ax = np.abs(rel_d[:, 0]) >= np.abs(rel_d[:, 1])
                fallback = np.zeros_like(normal[idx])
                fallback[ax, 0] = np.sign(rel_d[ax, 0]) or 1.0
                fallback[~ax, 1] = np.sign(rel_d[~ax, 1]) or 1.0
                normal[idx] = fallback

            penetration = r_tip - dist
            push_dir = -normal
            self.cube_xy = self.cube_xy + np.where(
                contact[:, None], push_dir * (0.85 * penetration)[:, None], 0.0
            )

            vn = np.sum((ee_vel - self.cube_vel_xy) * push_dir, axis=1)
            impulse = np.where(vn > 0.0, vn / (1.0 + eff_mass / 0.35), 0.0)
            self.cube_vel_xy = self.cube_vel_xy + np.where(contact[:, None], push_dir * impulse[:, None], 0.0)

            self.cube_xy = self.cube_xy + self.cube_vel_xy * dt
            speed = np.linalg.norm(self.cube_vel_xy, axis=1)
            decel = eff_mu * g * dt
            new_speed = np.maximum(0.0, speed - decel)
            velocity_factor = np.where(speed > 1e-6, new_speed / np.maximum(speed, 1e-8), 0.0)
            self.cube_vel_xy = self.cube_vel_xy * velocity_factor[:, None]

            self.cube_xy[:, 0] = np.clip(self.cube_xy[:, 0], s.workspace_x_bounds[0] - 0.05, s.workspace_x_bounds[1] + 0.05)
            self.cube_xy[:, 1] = np.clip(self.cube_xy[:, 1], s.workspace_y_bounds[0] - 0.05, s.workspace_y_bounds[1] + 0.05)

    # ------------------------------------------------------------------
    # Frozen observation / reward helpers
    # ------------------------------------------------------------------
    def _build_obs(self) -> np.ndarray:
        s = self.spec
        obs = np.empty((self.num_envs, OBS_DIM), dtype=np.float32)
        ws = np.asarray(s.workspace_center, dtype=np.float32)
        obs[:, 0:2] = self.ee_xy - ws
        obs[:, 2:4] = self.cube_xy - self.ee_xy
        obs[:, 4:6] = self.target_xy - self.cube_xy
        obs[:, 6:8] = self.last_action
        return obs

    def _compute_reward(
        self, prev_cube_target_dist: np.ndarray, norm_action: np.ndarray, prev_action: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        s = self.spec
        ee_cube_dist = np.linalg.norm(self.cube_xy - self.ee_xy, axis=1)
        cube_target_dist = np.linalg.norm(self.target_xy - self.cube_xy, axis=1)
        is_success = (cube_target_dist <= s.target_radius).astype(np.float32)

        reach_term = -s.reach_weight * ee_cube_dist
        push_term = -s.push_weight * cube_target_dist
        progress_term = s.progress_weight * (prev_cube_target_dist - cube_target_dist)
        act_diff = norm_action - prev_action
        action_penalty = -s.action_reg_weight * np.sum(act_diff * act_diff, axis=1)
        bonus_term = s.success_bonus * is_success
        reward = reach_term + push_term + progress_term + action_penalty + bonus_term
        parts = {
            "reward_reach": reach_term,
            "reward_push": push_term,
            "reward_progress": progress_term,
            "reward_action_reg": action_penalty,
            "reward_bonus": bonus_term,
            "ee_cube_dist": ee_cube_dist,
            "cube_target_dist": cube_target_dist,
        }
        return reward.astype(np.float32), parts

    # ------------------------------------------------------------------
    # Gym-style batched API
    # ------------------------------------------------------------------
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, VectorEnvInfo]:
        s = self.spec
        norm_action = np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)
        if norm_action.shape != (self.num_envs, 2):
            raise ValueError(f"Expected action shape ({self.num_envs}, 2), got {norm_action.shape}")

        prev_action = self.last_action.copy()
        prev_dist = np.linalg.norm(self.target_xy - self.cube_xy, axis=1)
        desired_ee_xy = np.clip(
            self.ee_xy + norm_action * s.max_delta_xy,
            np.array([s.workspace_x_bounds[0], s.workspace_y_bounds[0]], dtype=np.float32),
            np.array([s.workspace_x_bounds[1], s.workspace_y_bounds[1]], dtype=np.float32),
        )

        self._physics(desired_ee_xy)
        self.step_count += 1
        self.last_action = norm_action

        reward, parts = self._compute_reward(prev_dist, norm_action, prev_action)
        cube_target_dist = parts["cube_target_dist"]
        is_success = cube_target_dist <= s.target_radius
        newly_success = is_success & (self.first_success_step < 0)
        self.first_success_step = np.where(newly_success, self.step_count, self.first_success_step)
        self.ever_success = self.ever_success | is_success

        done = self.step_count >= s.max_episode_steps
        completion_steps = np.where(self.first_success_step >= 0, self.first_success_step, s.max_episode_steps)
        info = VectorEnvInfo(
            is_success=is_success,
            ever_success=self.ever_success.copy(),
            final_position_error=cube_target_dist.astype(np.float32),
            completion_time_sec=(completion_steps * s.control_dt).astype(np.float32),
            completion_steps=completion_steps,
        )
        next_obs = self._build_obs()
        finished = np.flatnonzero(done)
        if finished.size:
            self._reset_indices(finished)
            # Standard vectorized-env convention: done lanes return the NEW episode's
            # initial observation, so the next network input matches the internal state.
            next_obs[finished] = self._build_obs()[finished]
        return next_obs, reward, done.astype(np.float32), info

    def close(self) -> None:
        return None
