"""Run frozen policy on top_cam RGB detections and save a headless video and trace."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from deploy.perception_inference import Inference, TableCamera
from env.nero_push_base_env import NeroPushBaseEnv


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model", required=True, type=Path)
    args.add_argument("--seed", type=int, default=50000)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--calibration", type=Path, help="JSON from deploy.calibrate_top_cam")
    opts = args.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    env = NeroPushBaseEnv(backend="mujoco")
    inference = Inference.load(opts.model)
    camera = TableCamera(**json.loads(opts.calibration.read_text())) if opts.calibration else TableCamera()
    video = cv2.VideoWriter(str(opts.out / "replay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                            env.spec.control_hz, camera.size)
    if not video.isOpened():
        raise RuntimeError("Video encoder unavailable")
    rows = []
    try:
        _, info = env.reset(seed=opts.seed)
        issued = np.zeros(2, np.float32)
        for step in range(env.spec.max_episode_steps):
            rgb = env.render(camera_name="top_cam", width=camera.size[0], height=camera.size[1])
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            result = inference.from_frame(camera, rgb, info["ee_xy"], info["target_xy"], issued)
            error = None
            estimate = [None, None]
            delta = np.zeros(2, np.float32)
            if result is None:
                issued = np.zeros(2, np.float32)
                label = "marker lost: hold"
            else:
                uv, estimate, command = result
                issued, delta = command.action, command.delta_xy
                error = float(np.linalg.norm(estimate - info["cube_xy"]))
                cv2.circle(bgr, tuple(np.rint(uv).astype(int)), 6, (0, 220, 255), 1)
                label = f"cube ({estimate[0]:.3f}, {estimate[1]:.3f}) m"
            cv2.putText(bgr, f"{step:03d} {label}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            video.write(bgr)
            _, _, done, timeout, info = env.step(issued)
            rows.append([step, int(result is not None), *estimate, error, *delta, info["final_position_error"]])
            if done or timeout:
                break
    finally:
        video.release()
        env.close()
    with (opts.out / "replay.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "detected", "cube_x_m", "cube_y_m", "localization_error_m",
                         "delta_x_m", "delta_y_m", "post_step_target_error_m"])
        writer.writerows(rows)
    print(f"{len(rows)} frames; {sum(r[1] for r in rows)} detections; first hit: {info['first_success_step']}")


if __name__ == "__main__":
    main()
