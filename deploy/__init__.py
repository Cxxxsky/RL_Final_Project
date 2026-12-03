"""Stage 4/5 Module (`deploy`) — Coordinated by Xinzhe Du (RTX 4090) & Shuguo Hu (Nero Arm).

Scope:
- Stage 4 (Xinzhe Du, local RTX 4090): Implement camera cube pose tracker (AprilTag / HSV
  homography) + frozen `.npz` policy inference wrapper (`deploy/perception_inference.py`)
  and local 4090 visualization/replay verification.
- Stage 5 (Shuguo Hu, AgileX Nero hardware): Connect `pyAgxArm` at 20 Hz with fixed tool
  height `z0` & workspace safety clamp (`deploy/nero_hardware_runner.py`), log brief
  hardware round-trip latency measurements, run repeated frozen-policy trials across
  Groups A/B/C/D from shared initial poses, save logs to `results/hardware/`, record the
  demonstration video, and complete Section 4 of `report/REPORT_DRAFT.md`.
"""
