"""Recreate selected MuJoCo frames using the logged executed actions."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from env.nero_push_base_env import NeroPushBaseEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with args.trace.open(newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    env = NeroPushBaseEnv(backend="mujoco")
    try:
        for group in ("group_geometry", "group_G"):
            obs, info = env.reset(seed=94007)
            rows = [r for r in all_rows if r["method"] == group]
            assert len(rows) == 100
            for step in range(101):
                if step:
                    row = rows[step - 1]
                    action = np.array([float(row[k]) for k in ("executed_x", "executed_y")], dtype=np.float32)
                    obs, _, _, _, info = env.step(action)
                    cube = [float(row[k]) for k in ("cube_x_m", "cube_y_m")]
                    np.testing.assert_allclose(info["cube_xy"], cube, atol=1e-6, rtol=0)
                if step in (0, 73, 100):
                    rgb = env.render(camera_name="top_cam")
                    assert cv2.imwrite(str(args.out / f"{group}_{step:03d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        env.close()


if __name__ == "__main__":
    main()
