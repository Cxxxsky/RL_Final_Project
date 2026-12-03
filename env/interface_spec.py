"""Frozen Interface Specification & Cross-Stage Utilities (Stage 1 Contract).

All 5 relay stages MUST adhere strictly to the dimensions, observation ordering,
action scaling, and `.npz` policy serialization format defined in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import yaml

# ============================================================================
# 1. Frozen Observation & Action Dimensions
# ============================================================================
# Single-frame observation vector (8-dim, float32):
#   idx 0..1: ee_rel_ws_xy    = (ee_xy - workspace_center_xy)          [meters]
#   idx 2..3: cube_rel_ee_xy  = (cube_xy - ee_xy)                      [meters]
#   idx 4..5: target_rel_cube = (target_xy - cube_xy)                  [meters]
#   idx 6..7: last_action_xy  = previously sent normalized command     [-1.0, 1.0]
OBS_DIM: int = 8
ACTION_DIM: int = 2
DEFAULT_HISTORY_LEN: int = 5
HISTORY_OBS_DIM: int = OBS_DIM * DEFAULT_HISTORY_LEN  # 40-dim when K=5

OBS_FIELD_NAMES: Tuple[str, ...] = (
    "ee_rel_ws_x",
    "ee_rel_ws_y",
    "cube_rel_ee_x",
    "cube_rel_ee_y",
    "target_rel_cube_x",
    "target_rel_cube_y",
    "last_action_x",
    "last_action_y",
)

ACTION_FIELD_NAMES: Tuple[str, ...] = ("delta_x_norm", "delta_y_norm")

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_SCENE_XML_PATH: Path = PROJECT_ROOT / "env" / "assets" / "nero_push_scene.xml"


@dataclass(frozen=True)
class EnvSpecConfig:
    """Typed environment parameters loaded from `configs/default.yaml`."""

    control_hz: int = 20
    sim_dt: float = 0.005
    substeps: int = 10
    max_episode_steps: int = 100
    max_delta_xy: float = 0.020
    fixed_tool_z: float = 0.025
    fixed_tool_quat: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
    pusher_radius: float = 0.015
    cube_half_size: float = 0.025
    cube_mass: float = 0.080
    sliding_friction: float = 0.35
    target_radius: float = 0.040
    workspace_center: Tuple[float, float] = (0.45, 0.00)
    workspace_x_bounds: Tuple[float, float] = (0.25, 0.65)
    workspace_y_bounds: Tuple[float, float] = (-0.25, 0.25)
    init_ee_x_range: Tuple[float, float] = (0.30, 0.38)
    init_ee_y_range: Tuple[float, float] = (-0.12, 0.12)
    init_cube_x_range: Tuple[float, float] = (0.40, 0.48)
    init_cube_y_range: Tuple[float, float] = (-0.10, 0.10)
    target_x_range: Tuple[float, float] = (0.52, 0.60)
    target_y_range: Tuple[float, float] = (-0.12, 0.12)
    min_init_cube_target_dist: float = 0.08

    # Shared reward coefficients
    reach_weight: float = 0.6
    push_weight: float = 2.0
    progress_weight: float = 8.0
    action_reg_weight: float = 0.01
    success_bonus: float = 5.0
    terminate_on_success: bool = False

    @property
    def control_dt(self) -> float:
        return 1.0 / float(self.control_hz)


def load_yaml_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load the global YAML configuration dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_env_spec(config_path: Path | str = DEFAULT_CONFIG_PATH) -> EnvSpecConfig:
    """Build a frozen `EnvSpecConfig` from `configs/default.yaml`."""
    raw = load_yaml_config(config_path)
    e = raw["env"]
    r = raw["reward"]
    return EnvSpecConfig(
        control_hz=int(e["control_hz"]),
        sim_dt=float(e["sim_dt"]),
        substeps=int(e["substeps"]),
        max_episode_steps=int(e["max_episode_steps"]),
        max_delta_xy=float(e["max_delta_xy"]),
        fixed_tool_z=float(e["fixed_tool_z"]),
        fixed_tool_quat=tuple(float(v) for v in e["fixed_tool_quat"]),  # type: ignore[arg-type]
        pusher_radius=float(e["pusher_radius"]),
        cube_half_size=float(e["cube_half_size"]),
        cube_mass=float(e["cube_mass"]),
        sliding_friction=float(e["sliding_friction"]),
        target_radius=float(e["target_radius"]),
        workspace_center=(float(e["workspace_center"][0]), float(e["workspace_center"][1])),
        workspace_x_bounds=(float(e["workspace_x_bounds"][0]), float(e["workspace_x_bounds"][1])),
        workspace_y_bounds=(float(e["workspace_y_bounds"][0]), float(e["workspace_y_bounds"][1])),
        init_ee_x_range=(float(e["init_ee_x_range"][0]), float(e["init_ee_x_range"][1])),
        init_ee_y_range=(float(e["init_ee_y_range"][0]), float(e["init_ee_y_range"][1])),
        init_cube_x_range=(float(e["init_cube_x_range"][0]), float(e["init_cube_x_range"][1])),
        init_cube_y_range=(float(e["init_cube_y_range"][0]), float(e["init_cube_y_range"][1])),
        target_x_range=(float(e["target_x_range"][0]), float(e["target_x_range"][1])),
        target_y_range=(float(e["target_y_range"][0]), float(e["target_y_range"][1])),
        min_init_cube_target_dist=float(e["min_init_cube_target_dist"]),
        reach_weight=float(r["reach_weight"]),
        push_weight=float(r["push_weight"]),
        progress_weight=float(r["progress_weight"]),
        action_reg_weight=float(r["action_reg_weight"]),
        success_bonus=float(r["success_bonus"]),
        terminate_on_success=bool(r["terminate_on_success"]),
    )


# ============================================================================
# 2. Observation Builder & Action Unscaling (Shared by Sim & Real Robot!)
# ============================================================================
def build_observation(
    ee_xy: np.ndarray,
    cube_xy: np.ndarray,
    target_xy: np.ndarray,
    last_action_xy: np.ndarray,
    workspace_center: Sequence[float] = (0.45, 0.00),
) -> np.ndarray:
    """Construct the exact 8-dim observation vector used in both Sim and Real."""
    ws = np.asarray(workspace_center, dtype=np.float32)
    ee = np.asarray(ee_xy, dtype=np.float32)
    cube = np.asarray(cube_xy, dtype=np.float32)
    target = np.asarray(target_xy, dtype=np.float32)
    last_act = np.clip(np.asarray(last_action_xy, dtype=np.float32), -1.0, 1.0)

    obs = np.empty(OBS_DIM, dtype=np.float32)
    obs[0:2] = ee - ws
    obs[2:4] = cube - ee
    obs[4:6] = target - cube
    obs[6:8] = last_act
    return obs


def clip_and_scale_action(
    raw_action: np.ndarray,
    current_ee_xy: np.ndarray,
    spec: EnvSpecConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clip normalized policy output to [-1, 1]^2 and compute bounded planar target (x, y).

    Returns:
        norm_action: Clipped action in [-1, 1]^2 (float32).
        desired_ee_xy: Bounded target (x, y) inside workspace limits (float32).
    """
    norm_action = np.clip(np.asarray(raw_action, dtype=np.float32), -1.0, 1.0)
    if norm_action.shape != (ACTION_DIM,):
        raise ValueError(f"Expected action shape ({ACTION_DIM},), got {norm_action.shape}")

    delta_xy = norm_action * spec.max_delta_xy
    next_xy = np.asarray(current_ee_xy, dtype=np.float32) + delta_xy
    next_xy[0] = np.clip(next_xy[0], spec.workspace_x_bounds[0], spec.workspace_x_bounds[1])
    next_xy[1] = np.clip(next_xy[1], spec.workspace_y_bounds[0], spec.workspace_y_bounds[1])
    return norm_action, next_xy


def compute_shared_reward(
    ee_xy: np.ndarray,
    cube_xy: np.ndarray,
    target_xy: np.ndarray,
    prev_cube_target_dist: float,
    norm_action: np.ndarray,
    prev_action: np.ndarray,
    spec: EnvSpecConfig,
) -> Tuple[float, Dict[str, float]]:
    """Compute the unified reward shared identically across Groups A, B, C, and D."""
    ee_cube_dist = float(np.linalg.norm(cube_xy - ee_xy))
    cube_target_dist = float(np.linalg.norm(target_xy - cube_xy))
    is_success = float(cube_target_dist <= spec.target_radius)

    reach_term = -spec.reach_weight * ee_cube_dist
    push_term = -spec.push_weight * cube_target_dist
    progress_term = spec.progress_weight * (prev_cube_target_dist - cube_target_dist)
    act_diff = norm_action - prev_action
    action_penalty = -spec.action_reg_weight * float(np.dot(act_diff, act_diff))
    bonus_term = spec.success_bonus * is_success

    total_reward = reach_term + push_term + progress_term + action_penalty + bonus_term
    breakdown = {
        "reward_total": total_reward,
        "reward_reach": reach_term,
        "reward_push": push_term,
        "reward_progress": progress_term,
        "reward_action_reg": action_penalty,
        "reward_bonus": bonus_term,
        "ee_cube_dist": ee_cube_dist,
        "cube_target_dist": cube_target_dist,
        "is_success": is_success,
    }
    return total_reward, breakdown


# ============================================================================
# 3. Framework-Agnostic Frozen Policy Serialization (`.npz`)
# ============================================================================
# Enables Cloud JAX/PyTorch training (Stages 2 & 3) to export lightweight weights
# that Evaluation (Stage 4) and Real-Robot SDK Control (Stage 5) run in <0.1 ms
# using pure NumPy without requiring JAX/CUDA installation on the robot controller!

def count_mlp_params(in_dim: int, hidden_dims: Sequence[int], out_dim: int = ACTION_DIM) -> int:
    """Count exact trainable parameters of a standard MLP policy mean network."""
    dims = [in_dim, *hidden_dims, out_dim]
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))


def save_policy_npz(
    filepath: Path | str,
    weights: Sequence[np.ndarray],
    biases: Sequence[np.ndarray],
    *,
    group: str,
    seed: int,
    use_history: bool,
    history_len: int = DEFAULT_HISTORY_LEN,
    activation: str = "tanh",
    obs_mean: np.ndarray | None = None,
    obs_std: np.ndarray | None = None,
) -> Path:
    """Save frozen MLP actor weights into a portable `.npz` checkpoint."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(weights) != len(biases) or len(weights) < 2:
        raise ValueError("weights and biases must have matching length >= 2")

    in_dim = HISTORY_OBS_DIM if use_history else OBS_DIM
    if weights[0].shape[0] != in_dim:
        raise ValueError(f"First layer input dim {weights[0].shape[0]} != expected {in_dim}")
    if weights[-1].shape[1] != ACTION_DIM:
        raise ValueError(f"Final layer output dim {weights[-1].shape[1]} != ACTION_DIM ({ACTION_DIM})")

    payload: Dict[str, Any] = {
        "num_layers": np.array(len(weights), dtype=np.int32),
        "group": np.array(group),
        "seed": np.array(seed, dtype=np.int32),
        "use_history": np.array(use_history, dtype=np.bool_),
        "history_len": np.array(history_len, dtype=np.int32),
        "activation": np.array(activation),
        "obs_mean": np.zeros(in_dim, dtype=np.float32) if obs_mean is None else np.asarray(obs_mean, dtype=np.float32),
        "obs_std": np.ones(in_dim, dtype=np.float32) if obs_std is None else np.asarray(obs_std, dtype=np.float32),
    }
    for idx, (w, b) in enumerate(zip(weights, biases)):
        payload[f"w_{idx}"] = np.asarray(w, dtype=np.float32)
        payload[f"b_{idx}"] = np.asarray(b, dtype=np.float32)

    np.savez(path, **payload)
    return path


@dataclass
class FrozenMLPPolicy:
    """Zero-dependency NumPy inference wrapper for exported `.npz` checkpoints."""

    weights: List[np.ndarray]
    biases: List[np.ndarray]
    group: str
    seed: int
    use_history: bool
    history_len: int
    activation: str
    obs_mean: np.ndarray
    obs_std: np.ndarray = field(repr=False)

    @classmethod
    def from_npz(cls, filepath: Path | str) -> "FrozenMLPPolicy":
        data = np.load(filepath, allow_pickle=False)
        num_layers = int(data["num_layers"])
        weights = [np.asarray(data[f"w_{i}"], dtype=np.float32) for i in range(num_layers)]
        biases = [np.asarray(data[f"b_{i}"], dtype=np.float32) for i in range(num_layers)]
        return cls(
            weights=weights,
            biases=biases,
            group=str(data["group"]),
            seed=int(data["seed"]),
            use_history=bool(data["use_history"]),
            history_len=int(data["history_len"]),
            activation=str(data["activation"]),
            obs_mean=np.asarray(data["obs_mean"], dtype=np.float32),
            obs_std=np.asarray(data["obs_std"], dtype=np.float32),
        )

    def act(self, obs_vec: np.ndarray) -> np.ndarray:
        """Compute deterministic bounded action in [-1, 1]^2 from observation vector."""
        x = (np.asarray(obs_vec, dtype=np.float32) - self.obs_mean) / np.maximum(self.obs_std, 1e-6)
        for i in range(len(self.weights) - 1):
            x = x @ self.weights[i] + self.biases[i]
            if self.activation == "tanh":
                x = np.tanh(x)
            elif self.activation == "relu":
                x = np.maximum(0.0, x)
            elif self.activation == "elu":
                x = np.where(x > 0.0, x, np.exp(np.minimum(x, 20.0)) - 1.0)
            else:
                raise ValueError(f"Unsupported activation: {self.activation}")
        out = x @ self.weights[-1] + self.biases[-1]
        return np.tanh(out).astype(np.float32)
