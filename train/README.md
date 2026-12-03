# Stage 2 — PPO Baseline Module (Baton #2: Zhiqi Zhang, 260010129)

This directory is the exclusive write area of Baton #2. It was synchronized with
`main` at tag `stage-1-env-ready` (`c794eff`) and does not modify the frozen
Stage 1 interface in `env/`.

## Files

| File | Purpose |
| :--- | :--- |
| `vector_env.py` | `VectorNeroPushEnv`: batched NumPy replica of `NeroPushBaseEnv(backend="numpy")`. Verified observation difference `0`, reward difference `< 3e-8` over 30 paired steps. Only nominal dynamics — no delay/noise/history. |
| `networks.py` | Capacity-matched `CurrentMLP` (8→256→256→2, 68,610 params) and `HistoryMLP` (40→242→242→2, 69,214 params); squashed-Gaussian actor with tanh mean exported via `save_policy_npz`. |
| `heuristic.py` | Vectorized two-phase pushing heuristic from Stage 1 `verify_stage1.py`, provided as an optional behavior-cloning warm-start utility for any group. |
| `train_ppo.py` | PPO entry point with GAE, clipped surrogate, minibatch epochs, value loss, entropy regularization and 3-seed orchestration. |

## Reproduction

```bash
# Cloud H100 (exact 20M steps/group, 2048 envs — config defaults)
python -m train.train_ppo --device cuda

# Local CPU reproducibility run (same budget, slower)
python -m train.train_ppo --device cpu

# Stage 2 handoff verification
python scripts/verify_stage2.py
```

Outputs are written to `checkpoints/group_A/`:
`seed_{0,1,2}.npz` (framework-agnostic policies), `seed_*_history.json`
(per-update curves), `seed_*_summary.json`, `group_A_summary.json` and
`group_A_training_curves.png`.

## Notes for Baton #3

* Reward coefficients were finalized by Baton #2 in `configs/default.yaml` and
  **must be used unchanged** by Groups B/C/D: `reach=4.0, push=3.0,
  progress=20.0, action_reg=0.01, success_bonus=10.0`.
* Actor exploration starts at `init_log_std=-0.7` with `entropy_coef=0.002`.
* `train/heuristic.py:build_history_obs()` repeats the current frame K=5 times
  if you want to apply the same BC warm-start to Groups C/D. If BC is used for
  any group, apply it to all four groups to preserve the controlled comparison.
* Do not edit `train/vector_env.py` to implement randomization; wrap it in
  `wrappers/` as planned so the nominal Group A dynamics stay frozen.
