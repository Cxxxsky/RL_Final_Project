"""Vectorized two-phase geometric pushing controller (Stage 1 solvability heuristic).

Exposed as an optional behavior-cloning warm start for the Stage 2 PPO baseline.
The same helper can be reused by Baton #3 for Groups B/C/D by stacking the
current observation K=5 times before calling `build_history_obs`.
"""

from __future__ import annotations

import numpy as np


def heuristic_actions(obs: np.ndarray, max_delta: float = 0.020) -> np.ndarray:
    """Return normalized planar commands for a batch of 8-dim observations."""
    cube_rel_ee = obs[:, 2:4]
    target_rel_cube = obs[:, 4:6]
    push_dist = np.linalg.norm(target_rel_cube, axis=1)
    push_dir = target_rel_cube / np.maximum(push_dist[:, None], 1e-6)

    # Stage behind the cube along the cube->target line, then drive through it.
    staging_offset = -push_dir * 0.038
    staging_err = cube_rel_ee + staging_offset
    lateral = cube_rel_ee - np.sum(cube_rel_ee * push_dir, axis=1)[:, None] * push_dir
    is_behind = np.sum(cube_rel_ee * push_dir, axis=1) > 0.015
    is_aligned = np.linalg.norm(lateral, axis=1) < 0.018
    push_now = is_behind & is_aligned & (np.linalg.norm(cube_rel_ee, axis=1) < 0.060)

    step_mag = np.minimum(max_delta, push_dist * 0.65 + 0.004)
    desired = np.where(
        push_now[:, None],
        push_dir * step_mag[:, None],
        staging_err * 0.85,
    )
    return np.clip(desired / max_delta, -1.0, 1.0).astype(np.float32)


def build_history_obs(obs: np.ndarray, history_len: int = 5) -> np.ndarray:
    """Repeat the current frame to form the frozen K-frame history (used by Group C/D)."""
    return np.tile(obs, (1, history_len)).astype(np.float32)
