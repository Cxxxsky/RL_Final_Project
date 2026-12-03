# group_B Stage 3 provenance

Owner: Zhanhong Lin (`260010153`). Trained locally on 2026-12-04 (UTC+8),
using `NVIDIA GeForce RTX 5060` and the frozen batched NumPy environment.

```bash
python -m wrappers.train_ablation --groups group_B --seeds 0 1 2 --device cuda --torch-threads 1
```

The recorded run used three group processes in parallel, with seeds sequential
inside each group. All nine policies are fresh PPO runs without BC. Shared
reward, 20M budget, PPO hyperparameters and actor dimensions are documented in
`../../wrappers/README.md` and the per-seed summaries. Each seed completed
489 updates / 20,029,440 actual transitions, matching Group A.

| Seed | Nominal success (100 eps) | Training-distribution success (100 eps) | Nominal final error (cm) | Pure training (s) | Including export/evaluations (s) |
| --- | --- | --- | --- | --- | --- |
| 0 | 21% | 24% | 9.87 | 292.8 | 293.6 |
| 1 | 13% | 26% | 10.68 | 293.3 | 294.1 |
| 2 | 18% | 21% | 10.37 | 289.4 | 289.9 |

Use `seed_0.npz`, `seed_1.npz`, `seed_2.npz` for evaluation. Files named
`seed_N_update_U.npz` are intermediate actor snapshots. JSON histories contain
all 489 updates; summaries record actual software/hardware, reward settings,
source/configuration digests and the final policy SHA256. These nominal and
training-distribution diagnostics do not replace Stage 4 held-out evaluation.
