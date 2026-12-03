# Group A frozen policies — provenance / 留痕

**Owner:** Baton #2, Zhiqi Zhang (`260010129`)  
**Base commit:** `c794eff` (`stage-1-env-ready`)  
**Training date:** 2026-12-03 (UTC+8)  
**Command:** `python -m train.train_ppo --device cpu`  
(Cloud equivalent: `python -m train.train_ppo --device cuda`; all hyper-parameters come from `configs/default.yaml`.)

## Files

| File | Content |
| :--- | :--- |
| `seed_0.npz`, `seed_1.npz`, `seed_2.npz` | Frozen deterministic `CurrentMLP` actors (`8 -> 256 -> 256 -> 2`, tanh, 68,610 params) in the framework-agnostic `.npz` format defined by `env.interface_spec.save_policy_npz`. Load with `FrozenMLPPolicy.from_npz(...)`. |
| `seed_*_history.json` | Per-update reward / success rate / final error / losses for that seed. |
| `seed_*_summary.json` | Full resolved config, step count, timing and deterministic evaluation for that seed. |
| `group_A_summary.json` | Aggregated 3-seed summary. |
| `group_A_training_curves.png` | Reward, running success rate and final error curves over all seeds. |
| `seed_*_update_*.npz` | Mid-training snapshots saved every 100 updates for auditability; **not** the final policies — use `seed_*.npz`. |

## Resolved training setup

* `num_envs=2048`, `unroll_length=20`, `batch_size=1280` (`rollout // num_minibatches`), `num_minibatches=32`, `update_epochs=4`.
* `total_env_steps=20,000,000` budget → 489 updates → `20,029,440` executed steps per seed.
* Adam `lr=3e-4`, `γ=0.99`, `λ_GAE=0.95`, `ε_clip=0.2`, `value_coef=0.5`, `entropy_coef=0.002`, grad-norm clip `0.5`.
* Squashed Gaussian actor, tanh mean, `init_log_std=-0.7`; deterministic `tanh(mean)` is what gets exported.
* Reward (finalized by Baton #2 for **all four groups**): `reach=4.0`, `push=3.0`, `progress=20.0`, `action_reg=0.01`, `success_bonus=10.0`.
* No history stacking and no randomization (Group A reference). No BC warm start was used for the final run.

## Results (100 deterministic episodes per seed)

| Seed | Success rate | Mean final error | Mean completion time | Wall clock |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 75.0% | 4.56 cm | 2.72 s | 275 s |
| 1 | 56.0% | 7.17 cm | 3.24 s | 274 s |
| 2 | 40.0% | 8.87 cm | 3.43 s | 275 s |
| **Mean** | **57.0%** | **6.87 cm** | **3.12 s** | — |

`python scripts/verify_stage2.py` independently re-evaluated the exported `.npz` files on a different reset seed: mean success `53.3%` (`64 / 54 / 42%`), mean final error `7.65 cm`; all 6 checks passed.

**Note for Baton #3:** do not retrain Group A. Use these frozen policies as the nominal reference and keep the reward coefficients and the 20M-step budget identical for Groups B/C/D.
