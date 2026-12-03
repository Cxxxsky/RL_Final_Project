"""Stage 4 Module (`eval`) — Assigned to Baton #4: Xinzhe Du (260010166).

Scope for Baton #4:
1. Evaluate all 12 frozen checkpoints (`checkpoints/group_{A,B,C,D}/seed_{0,1,2}.npz`)
   across the 4 held-out conditions defined in `configs/default.yaml`:
   `nominal`, `unseen_delays`, `sensing_bias`, and `combined_perturbations`.
2. Compute the 4 required metrics (autonomous success rate, final position error,
   completion time, and learning efficiency) showing individual seed results and
   run-level spread (Agarwal et al., NeurIPS 2021) -> save figures in `report/figures/`.
3. Export `checkpoints/best_for_real.json` nominating 1 representative seed per group,
   prepare local RTX 4090 perception/inference helper (`deploy/perception_inference.py`),
   and complete Section 3 of `report/REPORT_DRAFT.md` (including Failure Analysis).
"""
