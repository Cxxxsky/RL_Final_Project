# Stage 4 follow-up experiments

The two experiments have independent training and testing protocols. Group F is an archived label for the training-environment calibration. Final Group E is residual PPO and appears as `group_G` in the original checkpoint metadata. The official A/B/C/D evaluation and representative selection use [the main Stage 4 pipeline](../../results/stage4/README.md).

| Work | Reproduce training | Reproduce evaluation |
| --- | --- | --- |
| Servo calibration | In a clean checkout at `bb75a284`, apply `calibration/calibration-commit.patch` with `git am`, then run `python -m scripts.calibrate_servo DATA_DIR`. Train three seeds with the canonical `train.train_ppo` entry. Supply `--servo-calibration DATA_DIR/servo.json` only for the calibrated variant. Each variant uses the default 20M interaction budget. | In the Stage 4 review branch, run `python -m eval.held_out --backend mujoco --models PATH_TO_ALL_SIX_A_AND_F_NPZ --first-seed 92000 --episodes 100 --out OUT`. |
| Residual PPO | In a clean checkout at `bb75a284`, apply `residual/residual-experiment.patch` with `git am`. Run `python -m wrappers.train_ablation --groups group_plain_calibrated group_G --seeds 0 1 2 --total-env-steps 3000000 --servo-calibration DATA_DIR/servo.json --out-root OUT`. | Copy this branch's `eval/held_out.py` and `eval/extensions/residual/residual_suite.py` to the experiment checkout's `eval/`. Then run `python -m eval.residual_suite PATH_TO_ALL_SIX_CONTROL_AND_RESIDUAL_NPZ --first-seed 94000 --episodes 100 --out OUT`. |

The corrected evaluation scales the generated cube-table sliding contact from 0.35 to 0.21 in the combined condition. This reuses the original trained checkpoints. Per-episode CSVs, manifests, fit samples, and model files are in [results/stage4/extensions](../../results/stage4/extensions/). Python plotting scripts in the experiment subdirectories redraw the reported figures from the summary CSV files.

## Redraw the archived figures

From the Stage 4 repository root, run:

```bash
python eval/extensions/calibration/plot_servo.py results/stage4/extensions/calibration/fit/heldout_trajectories.csv report/figures/stage4_servo_trajectory
python eval/extensions/calibration/plot_af.py results/stage4/extensions/calibration/plot_data.csv report/figures/stage4_servo_comparison
python eval/extensions/residual/plot_comparison.py results/stage4/extensions/residual/plot_data.csv report/figures/stage4_residual_comparison
```
