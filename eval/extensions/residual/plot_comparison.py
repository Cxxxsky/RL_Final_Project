"""Reproduce the three controlled-method comparisons from the archived data."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.table.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                                "font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 3.75), layout="constrained")
    conditions = ("nominal", "unseen_delays", "sensing_bias", "combined_perturbations")
    names = ("Nominal", "Unseen delay", "Sensing bias", "Combined")
    positions = np.arange(len(names))
    for index, (group, label, color, marker) in enumerate((
        ("group_plain_calibrated", "Matched PPO", "#657476", "s"),
        ("group_geometry", "Geometry alone", "#B55832", "D"),
        ("group_G", "Residual PPO", "#247E91", "o"),
    )):
        rows = {r["condition"]: r for r in records if r["group"] == group}
        rates = [100*float(rows[c]["success_rate"]) for c in conditions]
        x = positions + (index-1)*.19
        ax.scatter(x, rates, label=label, color=color, marker=marker, s=31, zorder=3)
        for k, condition in enumerate(conditions):
            seed_rates = [float(s) for s in rows[condition]["seed_success_rates_pct"].split("/")]
            if len(seed_rates) > 1:
                ax.vlines(x[k], min(seed_rates), max(seed_rates), color=color, lw=1.3)
    ax.set(xticks=positions, xticklabels=names, ylabel="MuJoCo success rate (%)", ylim=(-4,104))
    ax.set_xlim(-.45,len(names)-.55)
    ax.grid(axis="y", color="#D8DEE2", linewidth=.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(frameon=False, ncols=3, loc="outside upper center")
    fig.savefig(args.output.with_suffix(".png"), dpi=600)
    fig.savefig(args.output.with_suffix(".svg"))
    fig.savefig(args.output.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
