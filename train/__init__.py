"""Stage 2 Module (`train`) — Assigned to Baton #2: Zhiqi Zhang (260010129).

Scope for Baton #2:
1. Implement cloud PPO training pipeline (`train/train_ppo.py`) using `MjxNeroPushEnv`
   (or vectorized `NeroPushBaseEnv`) with shared reward & equal interaction budget
   defined in `configs/default.yaml`.
2. Implement capacity-matched `CurrentMLP` (`[256, 256]`) and `HistoryMLP` (`[242, 242]`)
   and export trained policies via `env.interface_spec.save_policy_npz`.
3. Train Group A (No History, No Randomization) across 3 independent seeds `[0, 1, 2]`
   and save checkpoints + learning curves under `checkpoints/group_A/`.
4. Add `scripts/verify_stage2.py` and complete Section 2.2 of `report/REPORT_DRAFT.md`.
"""
