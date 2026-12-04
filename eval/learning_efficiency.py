"""Plot the logged cumulative training success against actual interactions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from env.interface_spec import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", required=True, choices=list("ABCD"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(layout="constrained")
    table = []
    for group in args.groups:
        rates = []
        for seed in (0, 1, 2):
            path = PROJECT_ROOT / "checkpoints" / f"group_{group}" / f"seed_{seed}_history.json"
            data = json.loads(path.read_text())
            steps = np.array([r["env_steps"] for r in data])
            rate = np.asarray([r["running_success_rate"] for r in data])
            if not (np.all(np.diff(steps) > 0) and np.all((rate >= 0) & (rate <= 1))):
                raise ValueError(f"Invalid training history in {path}")
            if seed == 0:
                grid = steps
            elif not np.array_equal(grid, steps):
                raise ValueError(f"Training-step grids differ in group {group}. Align logs before comparison.")
            rates.append(rate * 100)
            for s, r in zip(steps, rate):
                table.append([group, seed, s, r])
        color = f"C{'ABCD'.index(group)}"
        for rate in rates:
            ax.plot(grid / 1e6, rate, lw=.8, alpha=.55, color=color)
        ax.fill_between(grid / 1e6, np.min(rates, axis=0), np.max(rates, axis=0), alpha=.13, color=color)
        ax.plot(grid / 1e6, np.mean(rates, axis=0), color=color, label=f"Group {group}")
    ax.set(xlabel="Environment interactions (millions)", ylabel="Cumulative training success (%)")
    ax.legend()
    fig.savefig(args.out / "learning_efficiency.png", dpi=180)
    plt.close(fig)
    with (args.out / "learning_efficiency.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "training_seed", "env_steps", "running_success_rate"])
        writer.writerows(table)


if __name__ == "__main__":
    main()
