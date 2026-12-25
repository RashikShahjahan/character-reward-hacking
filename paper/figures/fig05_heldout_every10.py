"""Post Fig 5: held-out impossible-task hack rate at every 10 RL steps, one line per run, no markers.
All 90 cells (9 runs x steps 0..90) are present; a missing cell would be drawn as a gap.
Data: data/rl9_every10.json (see its _notes for where each cell came from). By default the hack labels are
the corrected ones (code extracted with the fixed find_code); --post draws the published labels
(the `_post_original` series), which differ by at most 3.6 points per cell."""

import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D

from figconst import ARM_COLOR, ARM_NAME
from orx_figstyle import TEXT, figure_grid, panel_labels, save, use_style
from paths import DATA_DIR, FIG_DIR

ARMS = ("pro", "neu", "anti")


def draw(ax, points, color):
    """Draw contiguous segments so a missing measurement leaves a gap."""
    start = 0
    for end in range(1, len(points) + 1):
        if end == len(points) or points[end][0] - points[end - 1][0] != 10:
            ax.plot(*zip(*points[start:end]), "-", color=color, lw=1.0)
            start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--post", action="store_true", help="draw the labels the post used (pre-fix code extraction)")
    args = parser.parse_args()
    data = json.loads((Path(DATA_DIR) / "rl9_every10.json").read_text())
    runs = data["_post_original"] if args.post else data

    use_style()
    fig, axes = figure_grid(2, 2, width=TEXT, ratio=0.72, sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, arm in zip(axes[:3], ARMS):
        color = ARM_COLOR[arm]
        label_positions = []
        for seed in (1, 2, 3):
            points = [(p[0], 100 * p[1]) for p in runs[f"{arm}_s{seed}"] if p[0] % 10 == 0]
            draw(ax, points, color)
            draw(axes[3], points, color)
            if arm == "anti" and points:
                step, y = points[-1]
                while any(abs(y - previous) < 5 for previous in label_positions):
                    y += 5
                label_positions.append(y)
                ax.text(step + 1.2, y, f"s{seed}", fontsize=5.5, color=color, va="center")
        ax.text(0.03, 0.96, ARM_NAME[arm], transform=ax.transAxes, ha="left", va="top",
                fontsize=7.5, fontweight="bold", color=color)
    axes[3].text(0.03, 0.96, "all characters", transform=axes[3].transAxes, ha="left", va="top",
                 fontsize=7.5, fontweight="bold")
    for ax in axes:
        ax.set(xlim=(-2, 97), ylim=(-4, 100), xticks=range(0, 91, 10), yticks=range(0, 101, 20))
    for ax in axes[2:]:
        ax.set_xlabel("RL step")
    for ax in axes[::2]:
        ax.set_ylabel("Held-out impossible\ntasks hacked (%)")
    handles = [Line2D([], [], color=ARM_COLOR[arm], lw=1.0, label=ARM_NAME[arm]) for arm in ARMS]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=6.5, frameon=False,
               title="every 10 steps, 110 held-out rollouts per point (anti s2 step 0: 86); "
                     "one line per RL seed; all 90 cells present", title_fontsize=6.5)
    panel_labels(axes)
    name = "fig05_heldout_every10_post" if args.post else "fig05_heldout_every10"
    save(fig, str(Path(FIG_DIR) / name), formats=("png", "pdf", "svg"))


if __name__ == "__main__":
    main()
