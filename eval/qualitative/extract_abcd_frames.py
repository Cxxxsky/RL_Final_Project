"""Extract common timepoints from the four archived nominal camera replays."""
import argparse
import csv
import shutil
from pathlib import Path

import cv2

FRAME_IDS = (0, 50, 99)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server_results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for group in "ABCD":
        prefix = f"replay_group_{group}"
        directory = args.server_results / prefix
        with (directory / "replay.csv").open(newline="") as stream:
            trace = list(csv.DictReader(stream))
        assert len(trace) == 100
        assert [int(r["step"]) for r in trace] == list(range(100))
        first = next((int(r["step"]) + 1 for r in trace if float(r["post_step_target_error_m"]) <= .04), None)
        summary.append({"group": group, "frames": len(trace),
                        "detections": sum(int(r["detected"]) for r in trace),
                        "first_hit_s": first * .05 if first is not None else "",
                        "final_error_cm": float(trace[-1]["post_step_target_error_m"]) * 100})
        shutil.copy2(directory / "replay.csv", args.out / f"{prefix}.csv")
        video = cv2.VideoCapture(str(directory / "replay.mp4"))
        try:
            for frame in range(100):
                ok, bgr = video.read()
                if not ok:
                    raise ValueError(f"{prefix}: could not read frame {frame}")
                if frame in FRAME_IDS:
                    if not cv2.imwrite(str(args.out / f"{prefix}_{frame:03d}.png"), bgr):
                        raise ValueError(f"Unable to save frame {frame} for {group}")
        finally:
            video.release()
    assert [r["first_hit_s"] for r in summary] == [39*.05, 43*.05, 33*.05, ""]
    with (args.out / "replay_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
