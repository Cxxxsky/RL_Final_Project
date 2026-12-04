# Camera calibration and frozen policy inference

Stage 4 validated the supplied MuJoCo `top_cam` in an RTX 5090 ACP job. The default camera coordinates and HSV detector describe the white marker in the simulated scene. For a physical installation, use the physical calibration points and a detector appropriate to the marker on the robot's table. Validate the coordinate frame, marker plane and axis signs before applying motion on the controller.

With a simulated RGB still at its native resolution, run the calibration tool and select the four desk-border intersections in top-left, top-right, bottom-right, bottom-left order. The built-in desk coordinates refer to the supplied scene. The generated JSON can be supplied to the replay tool.

```bash
python -m deploy.calibrate_top_cam top_cam.png table.json
python -m deploy.replay_top_cam --model checkpoints/group_A/seed_0.npz --seed 50008 --out replay --calibration table.json
```

`Inference.from_frame(camera, rgb, ee_xy, target_xy, last_action)` accepts RGB `uint8` in the calibrated resolution, Cartesian positions in metres in the same workspace frame, and the previously sent normalized command. The return contains the marker pixel centre, estimated cube XY and a `Command`. Use `Command.delta_xy` as the bounded displacement in metres. Call `Inference.reset()` on an episode reset. A missing or ambiguous marker returns `None`; the simulation replay then holds motion for that frame. `Inference.from_positions` accepts cube coordinates from an existing detector. History policies receive five oldest-to-newest frames, initially padded by the first frame.

The representative weight paths and hashes are in [best_for_real.json](../checkpoints/best_for_real.json). The E residual checkpoint encodes a correction and uses its dedicated composition path under the Stage 4 extensions.
