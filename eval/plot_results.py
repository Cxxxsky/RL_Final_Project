"""Plot training seeds as individual points with their observed min-to-max range."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.summary.open() as stream:
        rows = list(csv.DictReader(stream))
    groups = sorted({r["group"] for r in rows})
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    metrics = [("success_rate", "Success (%)", 100), ("mean_final_error_m", "Final error (cm)", 100),
               ("mean_first_hit_s_success_only", "First hit among successes (s)", 1)]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
    for ax, (metric, caption, scale) in zip(axes, metrics):
        for g, group in enumerate(groups):
            color = f"C{g % 10}"
            offset = (g - (len(groups) - 1) / 2) * .17
            for i, condition in enumerate(conditions):
                values = [float(r[metric]) * scale for r in rows
                          if r["group"] == group and r["condition"] == condition and r[metric] != ""]
                if not values:
                    continue
                x = i + offset
                ax.vlines(x, min(values), max(values), color=color)
                jitter = np.linspace(-.035, .035, len(values)) if len(values) > 1 else [0.]
                ax.scatter(x + np.asarray(jitter), values, color=color, s=23,
                           label=group if i == 0 else None)
        ax.set_ylabel(caption)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylim(-3, 103)
    axes[0].legend(ncol=min(4, len(groups)))
    axes[-1].set_xticks(range(len(conditions)), [c.replace("_", "\n") for c in conditions])
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
