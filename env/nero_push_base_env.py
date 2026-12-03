"""Base Nominal Environment for AgileX Nero Planar Cube Pushing (Stage 1).

Provides `NeroPushBaseEnv` with a clean Gymnasium-compatible interface:
    obs, info = env.reset(seed=...)
    obs, reward, terminated, truncated, info = env.step(action)

Supports two interchangeable physics backends out of the box:
1. `backend="mujoco"`: Steps `env/assets/nero_push_scene.xml` via DeepMind MuJoCo.
2. `backend="numpy"`: Analytical 2D rigid-body circle-vs-square contact + Coulomb
   friction solver matching the exact geometry, bounds, and 20 Hz timing when running
   in lightweight environments without C++ MuJoCo bindings installed.
`backend="auto"` (default) automatically selects `"mujoco"` if installed, else `"numpy"`.

Stage 3 Wrappers (delay queues, observation noise, history stacking, domain randomization)
MUST wrap this class externally without altering its nominal dynamics or reward logic.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from env.interface_spec import (
    ACTION_DIM,
    DEFAULT_CONFIG_PATH,
    DEFAULT_SCENE_XML_PATH,
    OBS_DIM,
    EnvSpecConfig,
    build_observation,
    clip_and_scale_action,
    compute_shared_reward,
    load_env_spec,
)

HAS_MUJOCO = bool(importlib.util.find_spec("mujoco"))
if HAS_MUJOCO:
    import mujoco  # type: ignore[import-not-found]


class NeroPushBaseEnv:
    """Nominal fixed-height planar cube pushing environment for AgileX Nero."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        scene_xml_path: Path | str = DEFAULT_SCENE_XML_PATH,
        backend: str = "auto",
        render_mode: Optional[str] = None,
    ) -> None:
        self.spec: EnvSpecConfig = load_env_spec(config_path)
        self.scene_xml_path = Path(scene_xml_path)
        self.render_mode = render_mode

        if backend == "auto":
            self.backend = "mujoco" if HAS_MUJOCO else "numpy"
        elif backend in ("mujoco", "numpy"):
            if backend == "mujoco" and not HAS_MUJOCO:
                raise RuntimeError("Requested backend='mujoco', but package `mujoco` is not installed.")
            self.backend = backend
        else:
            raise ValueError(f"Unknown backend '{backend}'. Expected 'auto', 'mujoco', or 'numpy'.")

        self.obs_dim: int = OBS_DIM
        self.action_dim: int = ACTION_DIM

        # Runtime state
        self._rng = np.random.default_rng(0)
        self._step_count: int = 0
        self._first_success_step: Optional[int] = None
        self._ee_xy = np.zeros(2, dtype=np.float32)
        self._cube_xy = np.zeros(2, dtype=np.float32)
        self._cube_vel_xy = np.zeros(2, dtype=np.float32)
        self._cube_yaw: float = 0.0
        self._target_xy = np.zeros(2, dtype=np.float32)
        self._last_action = np.zeros(2, dtype=np.float32)

        # Runtime domain parameters (modifiable by Stage 3 randomization wrapper via `set_dynamics_scales`)
        self._friction_scale: float = 1.0
        self._cube_mass_scale: float = 1.0

        # MuJoCo handles when backend == "mujoco"
        self._mj_model: Any = None
        self._mj_data: Any = None
        self._mj_renderer: Any = None
        if self.backend == "mujoco":
            self._init_mujoco()

    def _init_mujoco(self) -> None:
        if not self.scene_xml_path.exists():
            raise FileNotFoundError(f"MuJoCo scene XML missing at {self.scene_xml_path}")
        self._mj_model = mujoco.MjModel.from_xml_path(str(self.scene_xml_path))
        self._mj_data = mujoco.MjData(self._mj_model)
        self._ee_joint_x_qpos_adr = int(self._mj_model.jnt_qposadr[mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, "ee_slide_x")])
        self._ee_joint_y_qpos_adr = int(self._mj_model.jnt_qposadr[mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, "ee_slide_y")])
        self._cube_qpos_adr = int(self._mj_model.jnt_qposadr[mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")])
        self._ee_body_id = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "nero_ee"))
        self._cube_body_id = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "cube"))
        self._cube_geom_id = int(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom"))
        self._target_mocap_id = int(self._mj_model.body_mocapid[mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_zone")])
        self._nominal_cube_mass = float(self._mj_model.body_mass[self._cube_body_id])
        self._nominal_cube_friction = float(self._mj_model.geom_friction[self._cube_geom_id, 0])

    def set_dynamics_scales(self, friction_scale: float = 1.0, cube_mass_scale: float = 1.0) -> None:
        """Hook for Stage 3 Domain Randomization Wrapper to scale friction & cube mass cleanly."""
        self._friction_scale = float(np.clip(friction_scale, 0.2, 3.0))
        self._cube_mass_scale = float(np.clip(cube_mass_scale, 0.2, 3.0))
        if self.backend == "mujoco" and self._mj_model is not None:
            self._mj_model.geom_friction[self._cube_geom_id, 0] = self._nominal_cube_friction * self._friction_scale
            self._mj_model.body_mass[self._cube_body_id] = self._nominal_cube_mass * self._cube_mass_scale

    def _sample_initial_layout(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.spec
        ee_xy = np.array(
            [
                self._rng.uniform(*s.init_ee_x_range),
                self._rng.uniform(*s.init_ee_y_range),
            ],
            dtype=np.float32,
        )
        for _ in range(100):
            cube_xy = np.array(
                [
                    self._rng.uniform(*s.init_cube_x_range),
                    self._rng.uniform(*s.init_cube_y_range),
                ],
                dtype=np.float32,
            )
            target_xy = np.array(
                [
                    self._rng.uniform(*s.target_x_range),
                    self._rng.uniform(*s.target_y_range),
                ],
                dtype=np.float32,
            )
            min_clearance = s.pusher_radius + s.cube_half_size + 0.015
            if (
                np.linalg.norm(cube_xy - ee_xy) >= min_clearance
                and np.linalg.norm(target_xy - cube_xy) >= s.min_init_cube_target_dist
            ):
                return ee_xy, cube_xy, target_xy
        return (
            np.array([0.34, 0.0], dtype=np.float32),
            np.array([0.44, 0.0], dtype=np.float32),
            np.array([0.56, 0.0], dtype=np.float32),
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset episode state; supports optional deterministic layout via `options`."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._step_count = 0
        self._first_success_step = None
        self._last_action = np.zeros(2, dtype=np.float32)

        if options and "ee_xy" in options and "cube_xy" in options and "target_xy" in options:
            ee_xy = np.asarray(options["ee_xy"], dtype=np.float32).copy()
            cube_xy = np.asarray(options["cube_xy"], dtype=np.float32).copy()
            target_xy = np.asarray(options["target_xy"], dtype=np.float32).copy()
        else:
            ee_xy, cube_xy, target_xy = self._sample_initial_layout()

        self._target_xy = target_xy
        self._cube_vel_xy = np.zeros(2, dtype=np.float32)
        self._cube_yaw = 0.0

        if self.backend == "mujoco":
            mujoco.mj_resetData(self._mj_model, self._mj_data)
            # ee_slide_x / ee_slide_y are relative to body `nero_ee` default pos (0.34, 0.0, 0.025)
            # Wait: in XML `nero_ee` has pos="0.34 0.0 0.025" and joint range="0.25 0.65"?
            # Note: slide joint qpos is offset from body origin unless body is at (0, 0, 0.025).
            # We read actual world xpos after mj_forward to stay exact!
            self._set_mujoco_state(ee_xy, cube_xy, target_xy)
            self._sync_from_mujoco()
        else:
            self._ee_xy = ee_xy
            self._cube_xy = cube_xy

        obs = build_observation(
            self._ee_xy,
            self._cube_xy,
            self._target_xy,
            self._last_action,
            self.spec.workspace_center,
        )
        info = self._build_info(reward_breakdown={})
        return obs, info

    def _set_mujoco_state(self, ee_xy: np.ndarray, cube_xy: np.ndarray, target_xy: np.ndarray) -> None:
        ee_body_origin = self._mj_model.body_pos[self._ee_body_id, :2]
        self._mj_data.qpos[self._ee_joint_x_qpos_adr] = float(ee_xy[0] - ee_body_origin[0])
        self._mj_data.qpos[self._ee_joint_y_qpos_adr] = float(ee_xy[1] - ee_body_origin[1])
        self._mj_data.ctrl[0] = float(ee_xy[0] - ee_body_origin[0])
        self._mj_data.ctrl[1] = float(ee_xy[1] - ee_body_origin[1])

        c_adr = self._cube_qpos_adr
        self._mj_data.qpos[c_adr : c_adr + 3] = [float(cube_xy[0]), float(cube_xy[1]), self.spec.cube_half_size]
        self._mj_data.qpos[c_adr + 3 : c_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self._mj_data.qvel[:] = 0.0
        self._mj_data.mocap_pos[self._target_mocap_id] = [float(target_xy[0]), float(target_xy[1]), 0.001]
        mujoco.mj_forward(self._mj_model, self._mj_data)

    def _sync_from_mujoco(self) -> None:
        self._ee_xy = np.asarray(self._mj_data.xpos[self._ee_body_id, :2], dtype=np.float32).copy()
        self._cube_xy = np.asarray(self._mj_data.xpos[self._cube_body_id, :2], dtype=np.float32).copy()

    def _step_numpy_physics(self, desired_ee_xy: np.ndarray) -> None:
        """Substepped 2D rigid-body pushing physics (sphere tip vs box with Coulomb table friction)."""
        s = self.spec
        dt = s.sim_dt
        eff_mass = s.cube_mass * self._cube_mass_scale
        eff_mu = s.sliding_friction * self._friction_scale
        g = 9.81
        half = s.cube_half_size
        r_tip = s.pusher_radius

        for _ in range(s.substeps):
            # Critically-damped servo tracking desired planar target
            ee_err = desired_ee_xy - self._ee_xy
            max_sub_step = (s.max_delta_xy * 1.5) / s.substeps
            step_norm = float(np.linalg.norm(ee_err))
            if step_norm > max_sub_step and step_norm > 1e-8:
                ee_step = ee_err * (max_sub_step / step_norm)
            else:
                ee_step = ee_err
            prev_ee = self._ee_xy.copy()
            self._ee_xy = self._ee_xy + ee_step
            ee_vel = (self._ee_xy - prev_ee) / dt

            # Circle vs axis-aligned / low-rotation square signed distance contact
            rel = self._ee_xy - self._cube_xy
            closest_on_box = np.clip(rel, -half, half)
            diff = rel - closest_on_box
            dist = float(np.linalg.norm(diff))

            if dist < r_tip:
                if dist > 1e-6:
                    normal = diff / dist  # Points from cube toward pusher
                else:
                    # Deep overlap fallback along dominant axis
                    if abs(rel[0]) >= abs(rel[1]):
                        normal = np.array([np.sign(rel[0]) or 1.0, 0.0], dtype=np.float32)
                    else:
                        normal = np.array([0.0, np.sign(rel[1]) or 1.0], dtype=np.float32)

                penetration = r_tip - dist
                push_dir = -normal  # Points from pusher into cube
                # Position projection + contact velocity transfer
                self._cube_xy = self._cube_xy + push_dir * (0.85 * penetration)
                vn = float(np.dot(ee_vel - self._cube_vel_xy, push_dir))
                if vn > 0.0:
                    impulse = vn / (1.0 + eff_mass / 0.35)
                    self._cube_vel_xy = self._cube_vel_xy + push_dir * impulse

            # Integrate cube velocity & apply Coulomb sliding friction deceleration
            self._cube_xy = self._cube_xy + self._cube_vel_xy * dt
            speed = float(np.linalg.norm(self._cube_vel_xy))
            if speed > 1e-6:
                decel = eff_mu * g * dt
                new_speed = max(0.0, speed - decel)
                self._cube_vel_xy = self._cube_vel_xy * (new_speed / speed)
            else:
                self._cube_vel_xy[:] = 0.0

            # Keep cube on table bounds with soft margin
            self._cube_xy[0] = np.clip(self._cube_xy[0], s.workspace_x_bounds[0] - 0.05, s.workspace_x_bounds[1] + 0.05)
            self._cube_xy[1] = np.clip(self._cube_xy[1], s.workspace_y_bounds[0] - 0.05, s.workspace_y_bounds[1] + 0.05)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advance environment by one 20 Hz control step (`substeps` physics ticks)."""
        prev_action = self._last_action.copy()
        prev_cube_target_dist = float(np.linalg.norm(self._target_xy - self._cube_xy))

        norm_action, desired_ee_xy = clip_and_scale_action(action, self._ee_xy, self.spec)

        if self.backend == "mujoco":
            ee_body_origin = self._mj_model.body_pos[self._ee_body_id, :2]
            self._mj_data.ctrl[0] = float(desired_ee_xy[0] - ee_body_origin[0])
            self._mj_data.ctrl[1] = float(desired_ee_xy[1] - ee_body_origin[1])
            mujoco.mj_step(self._mj_model, self._mj_data, nstep=self.spec.substeps)
            self._sync_from_mujoco()
        else:
            self._step_numpy_physics(desired_ee_xy)

        self._step_count += 1
        self._last_action = norm_action

        reward, breakdown = compute_shared_reward(
            ee_xy=self._ee_xy,
            cube_xy=self._cube_xy,
            target_xy=self._target_xy,
            prev_cube_target_dist=prev_cube_target_dist,
            norm_action=norm_action,
            prev_action=prev_action,
            spec=self.spec,
        )

        is_success = bool(breakdown["is_success"] > 0.5)
        if is_success and self._first_success_step is None:
            self._first_success_step = self._step_count

        terminated = bool(is_success and self.spec.terminate_on_success)
        truncated = bool(self._step_count >= self.spec.max_episode_steps)

        obs = build_observation(
            self._ee_xy,
            self._cube_xy,
            self._target_xy,
            self._last_action,
            self.spec.workspace_center,
        )
        info = self._build_info(reward_breakdown=breakdown)
        return obs, float(reward), terminated, truncated, info

    def _build_info(self, reward_breakdown: Dict[str, float]) -> Dict[str, Any]:
        final_pos_error = float(np.linalg.norm(self._target_xy - self._cube_xy))
        is_success = bool(final_pos_error <= self.spec.target_radius)
        completion_steps = (
            self._first_success_step if self._first_success_step is not None else self.spec.max_episode_steps
        )
        info: Dict[str, Any] = {
            "backend": self.backend,
            "step": self._step_count,
            "ee_xy": self._ee_xy.copy(),
            "cube_xy": self._cube_xy.copy(),
            "target_xy": self._target_xy.copy(),
            "fixed_tool_z": self.spec.fixed_tool_z,
            # Proposal Section 'Evaluation' required metrics:
            "is_success": is_success,
            "final_position_error": final_pos_error,
            "completion_time_sec": float(completion_steps) * self.spec.control_dt,
            "first_success_step": self._first_success_step,
        }
        info.update(reward_breakdown)
        return info

    def render(self, camera_name: str = "iso_cam", width: int = 640, height: int = 480) -> Optional[np.ndarray]:
        """Render RGB frame when `mujoco` backend is active."""
        if self.backend != "mujoco":
            return None
        if self._mj_renderer is None:
            self._mj_renderer = mujoco.Renderer(self._mj_model, height=height, width=width)
        self._mj_renderer.update_scene(self._mj_data, camera=camera_name)
        return self._mj_renderer.render()

    def close(self) -> None:
        if self._mj_renderer is not None:
            self._mj_renderer.close()
            self._mj_renderer = None
