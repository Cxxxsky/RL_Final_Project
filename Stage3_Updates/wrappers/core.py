"""Stage 3 wrappers around the frozen Stage 2 batched simulator.

Sensor latency affects physical observations. The previous *sent* command is
always available locally without sensor latency. Cube sensing error is sampled
once in Cartesian coordinates and propagated consistently into both relative
position fields. Each lane has independent episode parameters and reset state.
Nominal operation reproduces ``VectorNeroPushEnv`` exactly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from env.interface_spec import OBS_DIM, EnvSpecConfig, load_yaml_config
from train.vector_env import VectorEnvInfo, VectorNeroPushEnv


def _indices(indices: np.ndarray | Sequence[int] | None, num_envs: int) -> np.ndarray:
    if indices is None:
        return np.arange(num_envs)
    result = np.asarray(indices)
    if result.dtype == bool:
        if result.shape != (num_envs,):
            raise ValueError("Boolean reset mask must have one entry per environment")
        return np.flatnonzero(result)
    result = np.asarray(result, dtype=np.intp).reshape(-1)
    if np.any((result < 0) | (result >= num_envs)):
        raise ValueError("Reset indices are outside the vector environment")
    return result


def _frames(frames: np.ndarray, indices: np.ndarray, num_envs: int, dim: int) -> np.ndarray:
    values = np.asarray(frames, dtype=np.float32)
    if values.shape == (num_envs, dim):
        return values[indices]
    if values.shape == (indices.size, dim):
        return values
    raise ValueError(f"Expected full ({num_envs}, {dim}) or selected ({indices.size}, {dim}) frames")


class ObservationBuffer:
    """Batched ring buffer; delay zero returns the frame just pushed.

    Reset fills every slot for selected lanes with the first frame. Reset accepts
    full (N,D) or selected (len(indices),D) frames and does not advance the ring.
    """

    def __init__(self, num_envs: int, max_delay: int, obs_dim: int = OBS_DIM) -> None:
        self.num_envs, self.max_delay, self.obs_dim = int(num_envs), int(max_delay), int(obs_dim)
        if self.num_envs <= 0 or self.max_delay < 0 or self.obs_dim <= 0:
            raise ValueError("Invalid buffer dimensions")
        self.buffer = np.zeros((self.max_delay + 1, self.num_envs, self.obs_dim), dtype=np.float32)
        self.cursor = 0
        self._lanes = np.arange(self.num_envs)

    def reset(self, frames: np.ndarray, indices: np.ndarray | Sequence[int] | None = None) -> None:
        selected = _indices(indices, self.num_envs)
        self.buffer[:, selected] = _frames(frames, selected, self.num_envs, self.obs_dim)[None]

    def push(self, frames: np.ndarray, delays: np.ndarray | int) -> np.ndarray:
        values = np.asarray(frames, dtype=np.float32)
        if values.shape != (self.num_envs, self.obs_dim):
            raise ValueError(f"Expected frame shape ({self.num_envs}, {self.obs_dim})")
        delay_values = np.asarray(delays)
        if delay_values.ndim == 0:
            delay_values = np.full(self.num_envs, delay_values)
        if delay_values.shape != (self.num_envs,) or np.any(~np.isfinite(delay_values)):
            raise ValueError("Delay must be a scalar or one finite value per environment")
        if np.any(delay_values != np.floor(delay_values)) or np.any((delay_values < 0) | (delay_values > self.max_delay)):
            raise ValueError(f"Delay must be an integer in [0, {self.max_delay}]")
        self.buffer[self.cursor] = values
        output = self.buffer[(self.cursor - delay_values.astype(np.intp)) % len(self.buffer), self._lanes].copy()
        self.cursor = (self.cursor + 1) % len(self.buffer)
        return output


class ActionQueue:
    """Per-lane command FIFO; reset initializes the actuator queue to zero."""

    def __init__(self, num_envs: int, max_delay: int) -> None:
        self.num_envs, self.max_delay = int(num_envs), int(max_delay)
        self._buffer = ObservationBuffer(self.num_envs, self.max_delay, obs_dim=2)

    @property
    def buffer(self) -> np.ndarray:
        return self._buffer.buffer

    def reset(self, indices: np.ndarray | Sequence[int] | None = None) -> None:
        selected = _indices(indices, self.num_envs)
        self._buffer.reset(np.zeros((selected.size, 2), dtype=np.float32), selected)

    def push(self, actions: np.ndarray, delays: np.ndarray | int) -> np.ndarray:
        return self._buffer.push(actions, delays)


class HistoryStack:
    """Oldest-to-newest K-frame history with repeated first-frame padding."""

    def __init__(self, num_envs: int, history_len: int = 5, obs_dim: int = OBS_DIM) -> None:
        self.num_envs, self.history_len, self.obs_dim = int(num_envs), int(history_len), int(obs_dim)
        if self.num_envs <= 0 or self.history_len <= 0 or self.obs_dim <= 0:
            raise ValueError("Invalid history dimensions")
        self.buffer = np.zeros((self.num_envs, self.history_len, self.obs_dim), dtype=np.float32)

    def reset(self, frames: np.ndarray, indices: np.ndarray | Sequence[int] | None = None) -> np.ndarray:
        selected = _indices(indices, self.num_envs)
        self.buffer[selected] = _frames(frames, selected, self.num_envs, self.obs_dim)[:, None]
        return self.get()

    def push(self, frames: np.ndarray) -> np.ndarray:
        values = np.asarray(frames, dtype=np.float32)
        if values.shape != (self.num_envs, self.obs_dim):
            raise ValueError(f"Expected frame shape ({self.num_envs}, {self.obs_dim})")
        self.buffer[:, :-1] = self.buffer[:, 1:]
        self.buffer[:, -1] = values
        return self.get()

    def get(self) -> np.ndarray:
        return self.buffer.reshape(self.num_envs, -1).copy()


class VectorNeroWrapper:
    """Delay, sensing, dynamics randomization and optional history.

    ``condition=None`` selects nominal or frozen training-time distributions via
    ``use_randomization``. A condition dict or held-out condition name selects
    fixed parameters instead. ``env`` / ``base_env`` expose the frozen simulator;
    its per-lane mass/friction arrays directly affect contact impulse/friction.
    The reset/step API matches Stage 2. Done lanes return fresh observations with
    local queues/history reset; rewards and success use true simulator state.
    """

    def __init__(self, num_envs: int, spec: EnvSpecConfig | None = None, seed: int = 0,
                 use_history: bool = False, use_randomization: bool = False,
                 config: Mapping[str, Any] | None = None,
                 condition: Mapping[str, Any] | str | None = None) -> None:
        self.config = dict(load_yaml_config() if config is None else config)
        self.use_history, self.use_randomization = bool(use_history), bool(use_randomization)
        self.num_envs = int(num_envs)
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.env = VectorNeroPushEnv(self.num_envs, spec=spec, seed=seed)
        self.base_env, self.spec = self.env, self.env.spec
        self.history_len = int(self.config["network"]["history_len"])
        self.obs_dim = OBS_DIM * (self.history_len if self.use_history else 1)
        self.action_dim = 2
        self._seed = int(seed)
        self._rng = self._make_rng(self._seed)
        self._condition = self._resolve_condition(condition)
        self.condition = dict(self._condition) if self._condition is not None else None
        randomization = self.config["randomization"]
        self._obs_range = self._integer_range(randomization["obs_delay_steps_range"])
        self._act_range = self._integer_range(randomization["act_delay_steps_range"])
        self._friction_range = self._positive_range(randomization["friction_scale_range"])
        self._mass_range = self._positive_range(randomization["cube_mass_scale_range"])
        self._training_noise = float(randomization["pos_noise_std_m"])
        if not np.isfinite(self._training_noise) or self._training_noise < 0:
            raise ValueError("Position noise must be finite and nonnegative")
        fixed_obs = int((self._condition or {}).get("obs_delay_steps", 0))
        fixed_act = int((self._condition or {}).get("act_delay_steps", 0))
        self.observation_buffer = ObservationBuffer(self.num_envs, max(self._obs_range[1], fixed_obs))
        self.action_queue = ActionQueue(self.num_envs, max(self._act_range[1], fixed_act))
        self.history = HistoryStack(self.num_envs, self.history_len)
        self.obs_delay_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.act_delay_steps = np.zeros(self.num_envs, dtype=np.int32)
        self.friction_scale, self.cube_mass_scale = self.env.friction_scale, self.env.cube_mass_scale
        self.pos_noise_std_m = np.zeros(self.num_envs, dtype=np.float32)
        self.pos_bias_xy_m = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.last_action = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.last_executed_action = np.zeros((self.num_envs, 2), dtype=np.float32)
        self._last_frame = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        self._last_obs = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)

    @staticmethod
    def _make_rng(seed: int) -> np.random.Generator:
        # Separate stream preserves the base simulator's reset/layout sequence.
        return np.random.default_rng(np.random.SeedSequence([seed, 3]))

    @staticmethod
    def _integer_range(values: Sequence[float]) -> tuple[int, int]:
        if len(values) != 2 or any(not np.isfinite(v) or v != int(v) for v in values):
            raise ValueError("Delay range must contain two integer endpoints")
        lo, hi = map(int, values)
        if lo < 0 or hi < lo:
            raise ValueError("Delay range must be nonnegative and ordered")
        return lo, hi

    @staticmethod
    def _positive_range(values: Sequence[float]) -> tuple[float, float]:
        if len(values) != 2:
            raise ValueError("Dynamics range must contain two endpoints")
        lo, hi = map(float, values)
        if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or hi < lo:
            raise ValueError("Dynamics range must be positive, finite and ordered")
        return lo, hi

    def _resolve_condition(self, condition: Mapping[str, Any] | str | None) -> dict[str, Any] | None:
        if condition is None:
            return None
        if isinstance(condition, str):
            conditions = self.config.get("evaluation", {}).get("held_out_conditions", {})
            if condition not in conditions:
                raise ValueError(f"Unknown held-out condition: {condition}")
            condition = conditions[condition]
        result = dict(condition)
        allowed = {"obs_delay_steps", "act_delay_steps", "pos_noise_std_m", "pos_bias_xy_m", "friction_scale", "cube_mass_scale"}
        if set(result) - allowed:
            raise ValueError(f"Unknown condition fields: {sorted(set(result) - allowed)}")
        for key in ("obs_delay_steps", "act_delay_steps"):
            value = result.get(key, 0)
            if not np.isfinite(value) or value != int(value) or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        noise = float(result.get("pos_noise_std_m", 0.0))
        if not np.isfinite(noise) or noise < 0:
            raise ValueError("Position noise must be finite and nonnegative")
        bias = np.asarray(result.get("pos_bias_xy_m", [0.0, 0.0]), dtype=np.float32)
        if bias.shape != (2,) or not np.isfinite(bias).all():
            raise ValueError("Position bias must contain two finite coordinates")
        for key in ("friction_scale", "cube_mass_scale"):
            value = float(result.get(key, 1.0))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        return result

    def _sample_parameters(self, indices: np.ndarray) -> None:
        count = indices.size
        if self._condition is not None:
            values = self._condition
            self.obs_delay_steps[indices] = int(values.get("obs_delay_steps", 0))
            self.act_delay_steps[indices] = int(values.get("act_delay_steps", 0))
            self.friction_scale[indices] = float(values.get("friction_scale", 1.0))
            self.cube_mass_scale[indices] = float(values.get("cube_mass_scale", 1.0))
            self.pos_noise_std_m[indices] = float(values.get("pos_noise_std_m", 0.0))
            self.pos_bias_xy_m[indices] = values.get("pos_bias_xy_m", [0.0, 0.0])
        elif self.use_randomization:
            self.obs_delay_steps[indices] = self._rng.integers(self._obs_range[0], self._obs_range[1] + 1, size=count)
            self.act_delay_steps[indices] = self._rng.integers(self._act_range[0], self._act_range[1] + 1, size=count)
            self.friction_scale[indices] = self._rng.uniform(*self._friction_range, size=count)
            self.cube_mass_scale[indices] = self._rng.uniform(*self._mass_range, size=count)
            self.pos_noise_std_m[indices], self.pos_bias_xy_m[indices] = self._training_noise, 0.0
        else:
            self.obs_delay_steps[indices], self.act_delay_steps[indices] = 0, 0
            self.friction_scale[indices], self.cube_mass_scale[indices] = 1.0, 1.0
            self.pos_noise_std_m[indices], self.pos_bias_xy_m[indices] = 0.0, 0.0

    def _sense(self, indices: np.ndarray | None = None) -> np.ndarray:
        selected = _indices(indices, self.num_envs)
        frame = self.env._build_obs()[selected].copy()
        error = self.pos_bias_xy_m[selected].copy()
        noisy = self.pos_noise_std_m[selected] > 0
        if noisy.any():
            error[noisy] += (self._rng.normal(size=(int(noisy.sum()), 2)) * self.pos_noise_std_m[selected][noisy, None]).astype(np.float32)
        # One noisy cube position: cube-ee gains e, target-cube loses e.
        frame[:, 2:4] += error
        frame[:, 4:6] -= error
        frame[:, 6:8] = self.last_action[selected]
        return frame

    def _reset_wrapper_indices(self, indices: np.ndarray) -> None:
        if indices.size == 0:
            return
        self._sample_parameters(indices)
        self.last_action[indices], self.last_executed_action[indices] = 0.0, 0.0
        first_frame = self._sense(indices)
        self.action_queue.reset(indices)
        self.observation_buffer.reset(first_frame, indices)
        self.history.reset(first_frame, indices)
        self._last_frame[indices] = first_frame

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._seed = int(seed)
            self._rng = self._make_rng(self._seed)
        _, info = self.env.reset(seed=seed)
        self._reset_wrapper_indices(np.arange(self.num_envs))
        self._last_obs = self.history.get() if self.use_history else self._last_frame.copy()
        return self._last_obs.copy(), info

    def reset_indices(self, indices: np.ndarray | Sequence[int]) -> np.ndarray:
        """Reset selected lanes without advancing or resensing other lanes."""
        selected = _indices(indices, self.num_envs)
        self.env._reset_indices(selected)
        self._reset_wrapper_indices(selected)
        if self.use_history:
            self._last_obs = self.history.get()
        else:
            self._last_obs[selected] = self._last_frame[selected]
        return self._last_obs.copy()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, VectorEnvInfo]:
        sent = np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)
        if sent.shape != (self.num_envs, 2) or not np.isfinite(sent).all():
            raise ValueError(f"Expected finite action shape ({self.num_envs}, 2)")
        previous_sent, previous_executed = self.last_action.copy(), self.env.last_action.copy()
        executed = self.action_queue.push(sent, self.act_delay_steps)
        _, reward, done, info = self.env.step(executed)
        # Replace only the frozen smoothness term with the sent-command term.
        executed_change = np.sum((executed - previous_executed) ** 2, axis=1)
        sent_change = np.sum((sent - previous_sent) ** 2, axis=1)
        reward = reward + self.spec.action_reg_weight * (executed_change - sent_change)
        self.last_action[:], self.last_executed_action[:] = sent, executed
        frame = self.observation_buffer.push(self._sense(), self.obs_delay_steps)
        # Sensor delay never delays locally known command history.
        frame[:, 6:8] = sent
        self.history.push(frame)
        self._last_frame[:] = frame
        # Base.step has reset physical done lanes; reset only their local state.
        self._reset_wrapper_indices(np.flatnonzero(done > 0))
        self._last_obs = self.history.get() if self.use_history else self._last_frame.copy()
        return self._last_obs.copy(), reward.astype(np.float32), done, info

    def close(self) -> None:
        self.env.close()


def make_ablation_env(group: str, num_envs: int, spec: EnvSpecConfig | None = None,
                      seed: int = 0, config: Mapping[str, Any] | None = None,
                      condition: Mapping[str, Any] | str | None = None) -> VectorNeroWrapper:
    """Construct an A/B/C/D environment from the frozen ablation matrix."""
    cfg = load_yaml_config() if config is None else config
    if group not in cfg["ablation_groups"]:
        raise ValueError(f"Unknown ablation group: {group}")
    settings = cfg["ablation_groups"][group]
    return VectorNeroWrapper(num_envs, spec=spec, seed=seed,
                             use_history=settings["use_history"],
                             use_randomization=settings["use_randomization"],
                             config=cfg, condition=condition)
