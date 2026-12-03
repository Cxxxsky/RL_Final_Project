# Stage 3 — observation history and randomized training

Owner: Zhanhong Lin (`260010153`). This module extends the frozen Stage 2
NumPy vector environment. It does not change `env/`, `train/`, the Group A
checkpoints, or the shared reward/configuration.

## Reproduce

Install the minimal training dependencies (the MuJoCo/MJX stack is not needed
for the same batched NumPy backend used by the supplied Group A runs):

```bash
python -m pip install -r wrappers/requirements.txt
python -m wrappers.train_ablation --groups group_B group_C group_D --seeds 0 1 2 --device cpu --torch-threads 1
python scripts/verify_stage3.py
```

Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS` to `1`
before launching Python to avoid thread oversubscription for the small MLPs.
Use `--device cuda` on a compatible PyTorch/CUDA host. `--skip-completed`
can skip completed runs whose resolved settings and artifacts match the
requested experiment. A smoke run must use a separate `--out-root` so that
short-budget weights never replace the final checkpoints.

The defaults preserve the supplied Group A training protocol: 2,048 lanes,
20 steps per rollout, 32 minibatches of 1,280 samples, four PPO epochs,
489 updates and 20,029,440 executed transitions per seed (whole-rollout
rounding of the 20M budget). There is no behavior-cloning warm start.
`group_B` uses the 68,610-parameter CurrentMLP; `group_C` and `group_D` use
the 69,214-parameter HistoryMLP. Optimizer, reward weights and exploration
settings come from the frozen configuration and Stage 2 implementation.
Capacity matching refers to the exported actors. The critic retains two
256-unit hidden layers and receives the corresponding 8- or 40-value input.
As in Group A, deterministic evaluation and export use `actor.forward(obs)`
directly; stochastic rollouts use the inherited squashed sampling path.

## Wrapper contract

`VectorNeroWrapper` has the same batched `reset`/`step` interface as
`VectorNeroPushEnv`. `ObservationBuffer`, `ActionQueue`, and `HistoryStack`
are independently usable primitives; see `core.py` for their contracts.

| Group | History | Training randomization | Observation |
| --- | --- | --- | --- |
| B | off | on | 8 float32 values |
| C | five frames | off | 40 float32 values |
| D | five frames | on | 40 float32 values |

At each lane's episode reset, B/D independently sample sensor and actuator
delays uniformly from integers 0–3 (0–150 ms at 20 Hz), friction multiplier
from `[0.65, 1.35]`, and mass multiplier from `[0.70, 1.30]`. Those values
remain fixed during the episode. A fresh Gaussian error with 3 mm standard
deviation independently on each coordinate is applied to
the measured cube position each step; the same error enters cube-minus-EE
and target-minus-cube with opposite signs. EE and target coordinates are
not independently corrupted. A fixed cube-position bias can be requested
for evaluation.

Queues start with zero actuator commands and copies of the initial sensor
frame. Sensor latency affects the position fields; the controller knows its
most recently issued command, so `obs[6:8]` always describes that command.
The action-smoothness penalty also uses consecutive issued commands.
History is ordered oldest to newest and initially repeats the first
delivered frame five times. Done lanes return a new episode observation
and clear their own queues/history without resetting other lanes.

For later evaluation, construct, for example:

```python
from wrappers import VectorNeroWrapper

env = VectorNeroWrapper(
    256, seed=123, use_history=True, use_randomization=False,
    condition="unseen_delays",
)
obs, _ = env.reset(seed=123)
# obs.shape == (256, 40); all four held-out condition names are supported.
```

The deterministic metrics saved during training include nominal evaluation
and, separately, evaluation on that group's training distribution. They are
handoff diagnostics over 100 episodes per seed. The full four-condition,
three-seed comparison and real-robot trials belong to Stages 4 and 5.

## Artifacts and verification

Each `checkpoints/group_{B,C,D}/` contains three final `seed_N.npz` policies,
per-update JSON histories, resolved run summaries, intermediate actor
snapshots, a three-seed group summary, and a training-curves PNG. Use final
`seed_N.npz` files for evaluation. Load them through the existing
`env.interface_spec.FrozenMLPPolicy` without PyTorch on the inference host.
The last history row's `elapsed_sec` measures training; `wall_clock_sec` in
each summary also includes export and both deterministic evaluations.

`verify_stage3.py --skip-checkpoints` is a development-only wrapper check.
The default verification additionally requires all nine full-budget final
policies and training records. Do not mark Stage 3 complete using the
development option.
