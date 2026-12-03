"""Stage 3 Module (`wrappers`) — Assigned to Baton #3: Zhanhong Lin (260010153).

Scope for Baton #3:
1. Implement non-intrusive wrappers around `NeroPushBaseEnv` / `MjxNeroPushEnv`:
   - `ObservationDelayWrapper`: Ring buffer simulating sensor latency (0..4 steps).
   - `ActionQueueWrapper`: FIFO queue simulating actuator latency (0..4 steps).
   - `SensingNoiseWrapper`: Gaussian position noise & optional constant bias on `cube_xy`.
   - `DomainRandomizationWrapper`: Samples delay steps, friction scale, and cube mass scale
     from the fixed distributions in `configs/default.yaml` on reset.
   - `HistoryStackWrapper`: Concatenates the latest `K=5` observation frames (`40-dim`).
2. Reuse Stage 2's PPO trainer with identical interaction budgets (`20M` steps) to train
   Groups B, C, and D across seeds `[0, 1, 2]` -> `checkpoints/group_{B,C,D}/`.
3. Add `scripts/verify_stage3.py` and complete Section 2.3 of `report/REPORT_DRAFT.md`.
"""
