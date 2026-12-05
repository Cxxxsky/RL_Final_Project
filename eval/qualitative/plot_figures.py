"""Draw the Stage 4 system diagram and two matched replay panels."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
INK = "#202B39"
STATE = "#EDF3FB"
VISION = "#EDF6F3"
MODEL = "#F4F1FA"
ACTION = "#FFF3E7"
LINE = "#5B6C80"


def save(fig, figures, name):
    fig.savefig(figures / f"{name}.png", dpi=600)
    svg = figures / f"{name}.svg"
    fig.savefig(svg, format="svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def system_figure(figures):
    fig, ax = plt.subplots(figsize=(10.6, 3.4))
    fig.subplots_adjust(left=.02, right=.99, top=.99, bottom=.03)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    height = .137

    def box(x, y, width, label, fill):
        ax.add_patch(FancyBboxPatch((x, y - height/2), width, height,
                                   boxstyle="round,pad=.008,rounding_size=.012",
                                   facecolor=fill, edgecolor=LINE, linewidth=.75))
        ax.text(x + width/2, y, label, ha="center", va="center", color=INK, linespacing=1.2)
        return (x, y, width)

    def arrow(start, end, connection="arc3"):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9,
                                    connectionstyle=connection, color=LINE, linewidth=.9))

    def connect(a, b, curvature=0):
        x, y, width = a
        arrow((x + width + .01, y), (b[0] - .01, b[1]), f"arc3,rad={curvature}")

    for label, y in (("Training", .961), ("Quantitative evaluation", .658), ("Camera validation", .366)):
        ax.text(.021, y, label, color=INK, fontweight="bold", va="center", fontsize=11)

    train = box(.022, .81, .145, "Vectorized NumPy\ntraining simulator", STATE)
    ppo = box(.208, .81, .157, "PPO update", MODEL)
    weights = box(.558, .81, .147, "Frozen policy\nweights (.npz)", MODEL)
    connect(train, ppo)
    connect(ppo, weights)

    state = box(.022, .523, .145, "MuJoCo robot, cube\nand target state", STATE)
    perturb = box(.208, .523, .157, "Observation delay\nand sensing error", STATE)
    camera = box(.022, .231, .145, "MuJoCo top_cam\nRGB frame", VISION)
    locate = box(.208, .231, .157, "OpenCV calibration\nand cube detection", VISION)
    observe = box(.407, .377, .111, "Build robot and\ncube observation", VISION)
    policy = box(.558, .377, .147, "Frozen policy\ninference", MODEL)
    command = box(.744, .377, .104, "Bounded action\n+ command queue", ACTION)
    physics = box(.884, .377, .102, "Next MuJoCo\ncontrol step", STATE)

    connect(state, perturb)
    connect(camera, locate)
    connect(perturb, observe, .15)
    connect(locate, observe, -.15)
    connect(observe, policy)
    connect(policy, command)
    connect(command, physics)
    arrow((.6315, .728), (.6315, .457))
    ax.text(.646, .586, "Load weights", color=INK, fontsize=8.8, va="center")
    ax.text(.021, .07, "The command queue applies the specified action delay in held-out tests.",
            color=INK, fontsize=8.8, va="center")
    save(fig, figures, "stage4_simulation_system")


def keyframes(data, figures, subdir, policies, frame_ids, output, height, audit):
    fig, axes = plt.subplots(len(policies), len(frame_ids), figsize=(7.2, height))
    fig.subplots_adjust(left=.16, right=.99, top=1 - .34/height, bottom=.19/height,
                        wspace=.07, hspace=.14)
    for row, (prefix, label) in enumerate(policies):
        for col, frame in enumerate(frame_ids):
            ax = axes[row, col]
            image = mpimg.imread(data / subdir / f"{prefix}_{frame:03d}.png")
            if image.shape[:2] != (480, 640):
                raise ValueError(f"Unexpected source frame size for {prefix} at step {frame}")
            ax.imshow(image[101:377, 151:489])
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f"{frame * .05:.2f} s", pad=4)
        pos = axes[row, 0].get_position()
        fig.text(.145, pos.y0 + pos.height/2, label, ha="right", va="center")
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=figures / f"{output}.alignment.json",
                                          tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    save(fig, figures, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/stage4/qualitative")
    parser.add_argument("--figures", type=Path, default=ROOT / "report/figures")
    parser.add_argument("--audit", action="store_true", help="Run the optional Matplotlib panel alignment audit")
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 9, "svg.fonttype": "none"})
    system_figure(args.figures)
    abcd = tuple((f"replay_group_{group}", f"Group {group}\nSeed {seed}")
                 for group, seed in zip("ABCD", (0, 2, 2, 0)))
    keyframes(args.data, args.figures, "abcd", abcd, (0, 50, 99),
              "stage4_abcd_replay_keyframes", 6.95, args.audit)
    controls = (("group_geometry", "Geometry\nalone"), ("group_G", "Group E"))
    keyframes(args.data, args.figures, "residual", controls, (0, 73, 100),
              "stage4_residual_replay_keyframes", 3.85, args.audit)


if __name__ == "__main__":
    main()
