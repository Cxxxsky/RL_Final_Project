# Stage 4 results and artifacts

| Artifact | Contents |
| --- | --- |
| `final/test/` | 4,800 paired MuJoCo test episodes, condition-by-seed summaries, protocol and checkpoint hashes, and one failing trajectory per available condition and seed |
| `final/validation/` | 2,400 independent selection episodes, with the same schema |
| `final/learning_efficiency.csv` | Cumulative training success by group, seed and actual interaction count |
| `final/best_for_real.json` | One selected policy per official A/B/C/D group, with the validation metrics and checkpoint hashes |
| `replay_group_*/replay.csv` | Per-frame marker detections, location error and bounded displacement for each selected policy |
| [`qualitative/`](qualitative/) | Uncropped source frames for the A/B/C/D replay and the paired Group E example. See [the system and replay figure index](../../eval/qualitative/README.md). |
| `gpu.csv`, `renderer.txt` | Visual replay job's hardware and OpenGL renderer |
| `camera_run.log` | Original cloud run and replay output, retained as camera validation evidence |

Formal evaluation uses the final manifests in this directory. The original camera run evaluated an earlier contact protocol in which the table retained nominal friction, so its statistical output is superseded by the corrected-contact run. The camera replays were nominal and are traceable through job `pt-20o8l5wa`, with MP4 originals in the project's handoff archive.

Reproduce the data from the repository root with `NERO_BACKEND=mujoco bash scripts/run_stage4.sh A B C D`. Set `NERO_PYTHON` to the project's Python and `NERO_RESULTS` to the desired output root. `python scripts/verify_stage4.py` validates the committed results and selected policies against the frozen checkpoints and config. Run `python -m scripts.check_stage4_alignment` and `python -m scripts.check_stage4_friction` to verify timing and surface contact.
