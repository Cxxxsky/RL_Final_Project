"""Replot one of the three held-out contact checks from the archived CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path, help="Output path without extension")
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["profile"] == "push_fast"]
    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    for label, backend, field, color, ls, marker in (
        ("Original NumPy", "original_numpy", "cube_x_m", "#C45A3C", "--", "s"),
        ("Calibrated NumPy", "calibrated_numpy", "cube_x_m", "#247E91", "-", "o"),
        ("MuJoCo reference", "original_numpy", "ref_cube_x_m", "#252B33", ":", "D"),
    ):
        trace = [r for r in rows if r["training_backend"] == backend]
        time = [0] + [int(r["step"]) * .05 for r in trace]
        position = [0] + [(float(r[field]) - .48) * 100 for r in trace]
        ax.plot(time, position, color=color, ls=ls, marker=marker, ms=3, lw=1.45, label=label)
    ax.set(title="Held-out straight push", xlabel="Time (s)", ylabel="Cube forward displacement (cm)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9DEE4", linewidth=.45)
    fig.legend(frameon=False, loc="outside upper center", ncols=3)
    with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(args.output.with_suffix(".svg"))
        fig.savefig(args.output.with_suffix(".pdf"))
        fig.savefig(args.output.with_suffix(".png"), dpi=600)
    plt.close(fig)

if __name__ == "__main__":
    main()
