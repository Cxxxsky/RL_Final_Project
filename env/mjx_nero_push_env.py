"""Wait-free MuJoCo MJX / Playground Vectorized Environment for Cloud GPU PPO (Stage 2/3).

Note on XML joint limits: `nero_ee` body origin in `nero_push_scene.xml` is aligned with
joint coordinates via body offset subtraction so `MjxNeroPushEnv` can step thousands of
parallel environments on H100 via `jax.vmap` + `brax.training.agents.ppo`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
from pathlib import Path
from typing import Any, Dict

from env.interface_spec import (
    ACTION_DIM,
    DEFAULT_CONFIG_PATH,
    DEFAULT_SCENE_XML_PATH,
    OBS_DIM,
    EnvSpecConfig,
    load_env_spec,
)


@dataclass
class MjxPushState:
    """Functional state container compatible with Brax / MuJoCo Playground."""

    pipeline_state: Any
    obs: Any
    reward: Any
    done: Any
    metrics: Dict[str, Any]
    info: Dict[str, Any]


class MjxNeroPushEnv:
    """JAX / MJX GPU-accelerated Nero Planar Pushing Environment.

    Imported lazily so machines without `jax` / `mujoco.mjx` can still import `env` cleanly.
    """

    def __init__(
        self,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        scene_xml_path: Path | str = DEFAULT_SCENE_XML_PATH,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import mujoco
        from mujoco import mjx

        self._jax = jax
        self._jnp = jnp
        self._mjx = mjx

        self.spec: EnvSpecConfig = load_env_spec(config_path)
        self.mj_model = mujoco.MjModel.from_xml_path(str(scene_xml_path))
        self.mjx_model = mjx.put_model(self.mj_model)

        self._ee_body_id = int(mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "nero_ee"))
        self._cube_body_id = int(mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "cube"))
        self._ee_origin_xy = jnp.array(self.mj_model.body_pos[self._ee_body_id, :2], dtype=jnp.float32)
        self._ws_center = jnp.array(self.spec.workspace_center, dtype=jnp.float32)

    @property
    def observation_size(self) -> int:
        return OBS_DIM

    @property
    def action_size(self) -> int:
        return ACTION_DIM

    def reset(self, rng: Any) -> MjxPushState:
        jax, jnp, mjx = self._jax, self._jnp, self._mjx
        s = self.spec
        k1, k2, k3 = jax.random.split(rng, 3)

        ee_xy = jax.random.uniform(
            k1, (2,), minval=jnp.array([s.init_ee_x_range[0], s.init_ee_y_range[0]]), maxval=jnp.array([s.init_ee_x_range[1], s.init_ee_y_range[1]])
        )
        cube_xy = jax.random.uniform(
            k2, (2,), minval=jnp.array([s.init_cube_x_range[0], s.init_cube_y_range[0]]), maxval=jnp.array([s.init_cube_x_range[1], s.init_cube_y_range[1]])
        )
        target_xy = jax.random.uniform(
            k3, (2,), minval=jnp.array([s.target_x_range[0], s.target_y_range[0]]), maxval=jnp.array([s.target_x_range[1], s.target_y_range[1]])
        )

        qpos = jnp.zeros(self.mj_model.nq, dtype=jnp.float32)
        qvel = jnp.zeros(self.mj_model.nv, dtype=jnp.float32)
        ee_rel_joint = ee_xy - self._ee_origin_xy
        qpos = qpos.at[0:2].set(ee_rel_joint)
        qpos = qpos.at[2:5].set(jnp.array([cube_xy[0], cube_xy[1], s.cube_half_size], dtype=jnp.float32))
        qpos = qpos.at[5:9].set(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32))

        data = mjx.make_data(self.mjx_model)
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=ee_rel_joint)
        data = mjx.forward(self.mjx_model, data)

        last_action = jnp.zeros(2, dtype=jnp.float32)
        obs = jnp.concatenate([ee_xy - self._ws_center, cube_xy - ee_xy, target_xy - cube_xy, last_action])

        metrics = {
            "is_success": jnp.float32(0.0),
            "final_position_error": jnp.linalg.norm(target_xy - cube_xy),
        }
        info = {
            "step": jnp.int32(0),
            "target_xy": target_xy,
            "last_action": last_action,
        }
        return MjxPushState(
            pipeline_state=data,
            obs=obs,
            reward=jnp.float32(0.0),
            done=jnp.float32(0.0),
            metrics=metrics,
            info=info,
        )

    def step(self, state: MjxPushState, action: Any) -> MjxPushState:
        jax, jnp, mjx = self._jax, self._jnp, self._mjx
        s = self.spec

        norm_action = jnp.clip(action, -1.0, 1.0)
        prev_ee_xy = state.pipeline_state.xpos[self._ee_body_id, :2]
        prev_cube_xy = state.pipeline_state.xpos[self._cube_body_id, :2]
        target_xy = state.info["target_xy"]
        prev_dist = jnp.linalg.norm(target_xy - prev_cube_xy)

        desired_ee_xy = jnp.clip(
            prev_ee_xy + norm_action * s.max_delta_xy,
            jnp.array([s.workspace_x_bounds[0], s.workspace_y_bounds[0]]),
            jnp.array([s.workspace_x_bounds[1], s.workspace_y_bounds[1]]),
        )
        ctrl = desired_ee_xy - self._ee_origin_xy

        def _substep(data: Any, _: Any) -> tuple[Any, None]:
            data = data.replace(ctrl=ctrl)
            return mjx.step(self.mjx_model, data), None

        next_data, _ = jax.lax.scan(_substep, state.pipeline_state, None, length=s.substeps)

        ee_xy = next_data.xpos[self._ee_body_id, :2]
        cube_xy = next_data.xpos[self._cube_body_id, :2]
        ee_cube_dist = jnp.linalg.norm(cube_xy - ee_xy)
        cube_target_dist = jnp.linalg.norm(target_xy - cube_xy)
        is_success = jnp.where(cube_target_dist <= s.target_radius, 1.0, 0.0)

        act_diff = norm_action - state.info["last_action"]
        reward = (
            -s.reach_weight * ee_cube_dist
            - s.push_weight * cube_target_dist
            + s.progress_weight * (prev_dist - cube_target_dist)
            - s.action_reg_weight * jnp.dot(act_diff, act_diff)
            + s.success_bonus * is_success
        )

        next_step = state.info["step"] + 1
        done = jnp.where(next_step >= s.max_episode_steps, 1.0, 0.0)
        obs = jnp.concatenate([ee_xy - self._ws_center, cube_xy - ee_xy, target_xy - cube_xy, norm_action])

        metrics = {
            "is_success": is_success,
            "final_position_error": cube_target_dist,
        }
        next_info = {
            "step": next_step,
            "target_xy": target_xy,
            "last_action": norm_action,
        }
        return dc_replace(
            state,
            pipeline_state=next_data,
            obs=obs,
            reward=reward,
            done=done,
            metrics=metrics,
            info=next_info,
        )
