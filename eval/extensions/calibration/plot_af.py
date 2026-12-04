"""Plot three independent training-seed differences per evaluation condition."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path, help="Output path without extension")
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {"nominal": "Nominal", "unseen_delays": "Unseen delay",
              "sensing_bias": "Sensing bias", "combined_perturbations": "Combined perturbations"}
    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                                "font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
    ax.axvline(0, color="#A7ADB2", ls="--", lw=.8)
    markers = ("o", "s", "^")
    color = "#247E91"
    for i, condition in enumerate(labels):
        values = [float(row["F_minus_A_pp"]) for row in
                  sorted(rows, key=lambda r: r["training_seed"]) if row["condition"] == condition]
        assert len(values) == 3
        for j, value in enumerate(values):
            ax.scatter(value, i+(j-1)*.15, s=25, marker=markers[j], facecolors="none",
                       edgecolors=color, linewidths=1.15, label=f"Training seed {j}" if i == 0 else None)
        average = mean(values)
        ax.scatter(average, i, marker="|", s=130, color="#252B33", linewidths=1.5)
    handles, titles = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color="#252B33", lw=0, marker="|", mew=1.5, ms=9))
    titles.append("Mean")
    fig.legend(handles, titles, frameon=False, ncols=4, loc="outside upper center")
    ax.set(yticks=list(range(len(labels))), yticklabels=list(labels.values()),
           xlabel="Success rate difference, calibrated minus original (percentage points)")
    ax.set_ylim(3.55, -.55)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(args.output.with_suffix(".png"), dpi=600)
    fig.savefig(args.output.with_suffix(".svg"))
    fig.savefig(args.output.with_suffix(".pdf"))
    plt.close(fig)

if __name__ == "__main__":
    main()
