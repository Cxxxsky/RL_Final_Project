"""Stage 2 Handoff Verification Suite (`python scripts/verify_stage2.py`).

Checks (all runnable on CPU, no GPU required):
1. Capacity matching: CurrentMLP = 68,610 / HistoryMLP = 69,214 params (<1% diff).
2. The vectorized nominal env reproduces the frozen Stage 1 NumPy env trajectory.
3. Vector env 500-step stability and finite rewards for 128 parallel envs.
4. Group A checkpoints: seeds 0/1/2, npz schema, tanh action bounds, latency.
5. Frozen deterministic policies actually solve the pushing task in closed loop.
6. Training summaries/curves and frozen reward weights are present and consistent.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from env.interface_spec import (
    ACTION_DIM,
    HISTORY_OBS_DIM,
    OBS_DIM,
    FrozenMLPPolicy,
    count_mlp_params,
    load_env_spec,
    load_yaml_config,
)
from env.nero_push_base_env import NeroPushBaseEnv
from train.vector_env import VectorNeroPushEnv

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "group_A"


def verify_capacity() -> None:
    cfg = load_yaml_config()
    cur = tuple(cfg["network"]["current_mlp_hidden"])
    hist = tuple(cfg["network"]["history_mlp_hidden"])
    p_cur = count_mlp_params(OBS_DIM, cur, ACTION_DIM)
    p_hist = count_mlp_params(HISTORY_OBS_DIM, hist, ACTION_DIM)
    assert p_cur == 68610, f"CurrentMLP must have 68,610 params, got {p_cur}"
    assert p_hist == 69214, f"HistoryMLP must have 69,214 params, got {p_hist}"
    assert abs(p_cur - p_hist) / p_cur < 0.01
    try:
        from train.networks import CurrentMLP, HistoryMLP

        assert CurrentMLP(cur).param_count() == p_cur
        assert HistoryMLP(hist).param_count() == p_hist
        export_note = " (class export shapes verified)"
    except ImportError:
        export_note = " (torch not installed; counted from frozen spec)"
    print(
        f"[PASS] 1/6 Capacity matched: CurrentMLP {p_cur:,} vs HistoryMLP {p_hist:,} "
        f"(diff={abs(p_cur-p_hist)/p_cur*100:.2f}%){export_note}."
    )


def verify_vector_env_matches_stage1() -> None:
    spec = load_env_spec()
    layout = {
        "ee_xy": np.array([0.34, -0.03], dtype=np.float32),
        "cube_xy": np.array([0.43, 0.02], dtype=np.float32),
        "target_xy": np.array([0.57, -0.01], dtype=np.float32),
    }
    base = NeroPushBaseEnv(backend="numpy")
    obs_b, _ = base.reset(seed=7, options=layout)
    vec = VectorNeroPushEnv(1, spec=spec, seed=7)
    obs_v, _ = vec.reset()
    vec.ee_xy[0] = layout["ee_xy"]
    vec.cube_xy[0] = layout["cube_xy"]
    vec.target_xy[0] = layout["target_xy"]
    vec.last_action[0] = 0.0
    obs_v = vec._build_obs()

    rng = np.random.default_rng(42)
    max_obs_err = 0.0
    max_reward_err = 0.0
    for _ in range(30):
        action = rng.uniform(-1.0, 1.0, size=(ACTION_DIM,)).astype(np.float32)
        obs_b, reward_b, _, _, info_b = base.step(action)
        obs_v, reward_v, _, info_v = vec.step(action[None, :])
        max_obs_err = max(max_obs_err, float(np.max(np.abs(obs_b - obs_v[0]))))
        max_reward_err = max(max_reward_err, abs(float(reward_b) - float(reward_v[0])))
        assert info_b["is_success"] == bool(info_v.is_success[0])
    base.close()
    assert max_obs_err < 1e-5, f"Observation drift vs Stage 1 env: {max_obs_err}"
    assert max_reward_err < 1e-5, f"Reward drift vs Stage 1 env: {max_reward_err}"
    print(
        f"[PASS] 2/6 Vector env matches frozen Stage 1 numpy backend "
        f"(max |obs| diff={max_obs_err:.2e}, max |reward| diff={max_reward_err:.2e})."
    )


def verify_vector_stability() -> None:
    env = VectorNeroPushEnv(128, seed=2026)
    env.reset()
    rng = np.random.default_rng(2026)
    for _ in range(500):
        action = rng.uniform(-1.0, 1.0, size=(128, ACTION_DIM)).astype(np.float32)
        obs, reward, done, info = env.step(action)
        assert obs.shape == (128, OBS_DIM) and obs.dtype == np.float32
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(reward))
        assert np.all(np.isfinite(info.final_position_error))
    env.close()
    print("[PASS] 3/6 128-env x 500-step rollout finite and shape-stable.")


def closed_loop_eval(policy: FrozenMLPPolicy, env: VectorNeroPushEnv, episodes: int) -> Dict[str, float]:
    obs, _ = env.reset(seed=1234)
    successes: List[bool] = []
    errors: List[float] = []
    times: List[float] = []
    completed = 0
    while completed < episodes:
        action = np.stack([policy.act(o) for o in obs])
        obs, _, done, info = env.step(action)
        idx = np.flatnonzero(done > 0)
        take = min(idx.size, episodes - completed)
        if take:
            successes.extend(bool(v) for v in info.ever_success[idx[:take]])
            errors.extend(float(v) for v in info.final_position_error[idx[:take]])
            times.extend(float(v) for v in info.completion_time_sec[idx[:take]])
            completed += take
    return {
        "success_rate": float(np.mean(successes)),
        "mean_final_error_cm": float(np.mean(errors) * 100.0),
        "mean_completion_time_sec": float(np.mean(times)),
    }


def verify_checkpoints() -> None:
    policies = []
    for seed in (0, 1, 2):
        path = CHECKPOINT_DIR / f"seed_{seed}.npz"
        assert path.exists(), f"Missing Group A checkpoint: {path}"
        policy = FrozenMLPPolicy.from_npz(path)
        assert policy.group == "group_A" and policy.seed == seed
        assert not policy.use_history and policy.history_len == 5
        assert policy.activation == "tanh"
        dims = [OBS_DIM, 256, 256, ACTION_DIM]
        assert len(policy.weights) == 3
        for i, (w, b) in enumerate(zip(policy.weights, policy.biases)):
            assert w.shape == (dims[i], dims[i + 1]), f"seed {seed} layer {i} shape {w.shape}"
            assert b.shape == (dims[i + 1],)
        t0 = time.perf_counter()
        action = policy.act(np.zeros(OBS_DIM, dtype=np.float32))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        assert action.shape == (ACTION_DIM,) and np.all(np.abs(action) <= 1.0 + 1e-6)
        assert infer_ms < 5.0
        policies.append(policy)
    print("[PASS] 4/6 Group A checkpoints seed_0/1/2 load cleanly (<5 ms NumPy inference).")

    env = VectorNeroPushEnv(256, seed=99)
    results = [closed_loop_eval(p, env, 100) for p in policies]
    mean_sr = float(np.mean([r["success_rate"] for r in results]))
    mean_err = float(np.mean([r["mean_final_error_cm"] for r in results]))
    assert mean_sr >= 0.50, f"Group A deterministic mean success too low: {mean_sr*100:.1f}%"
    assert mean_err <= 9.0, f"Group A mean final error too high: {mean_err:.2f} cm"
    print(
        f"[PASS] 5/6 Closed-loop Group A policies: mean SR={mean_sr*100:.1f}% "
        f"(seeds: {[round(r['success_rate']*100,1) for r in results]}%), mean err={mean_err:.2f} cm."
    )


def verify_training_records() -> None:
    spec = load_env_spec()
    cfg = load_yaml_config()
    assert cfg["training"]["num_envs"] == 2048
    assert cfg["training"]["total_env_steps"] == 20_000_000
    assert spec.reach_weight == 4.0 and spec.push_weight == 3.0
    assert spec.progress_weight == 20.0 and spec.success_bonus == 10.0
    assert (CHECKPOINT_DIR / "group_A_training_curves.png").exists()
    assert (CHECKPOINT_DIR / "group_A_summary.json").exists()
    summary = json.loads((CHECKPOINT_DIR / "group_A_summary.json").read_text(encoding="utf-8"))
    assert summary["group"] == "group_A" and set(summary["trained_seeds"]) == {0, 1, 2}
    for run in summary["runs"]:
        assert run["policy_params"] == 68610
        assert run["total_env_steps"] > 0
        assert run["deterministic_eval"]["episodes"] >= 100
    print(
        "[PASS] 6/6 Training records, frozen reward weights and 20M/2048 cloud defaults verified "
        f"(local run: {summary['runs'][0]['total_env_steps']:,} steps/seed)."
    )


def main() -> None:
    print("=" * 76)
    print("Nero Planar Pushing — Stage 2 Handoff Verification")
    print("=" * 76)
    verify_capacity()
    verify_vector_env_matches_stage1()
    verify_vector_stability()
    verify_checkpoints()
    verify_training_records()
    print("=" * 76)
    print("STAGE 2 OK — Ready to tag `stage-2-ppo-ready` and hand off to Baton #3!")
    print("=" * 76)


if __name__ == "__main__":
    main()
