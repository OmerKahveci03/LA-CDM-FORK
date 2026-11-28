"""Summary figures for the final paper (final_paper/), drawn from recorded aggregate results.

The numbers are copied from docs/RESULTS_STORY.md and the statistics files it cites (MIMIC test set,
240 patients; validation curves of the training runs). No patient data is read. Accuracy intervals are
95% Wilson intervals on n = 240.

    python scripts/plot_paper.py --out-dir final_paper/figures
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

N = 240
# name: (DA accuracy %, cost per case $, HA final hypothesis % = "defer", group)
SYSTEMS = {
    "Baseline (LA-CDM repro.)": (85.4, 1259, 87.1, "ref"),
    "Baseline DA + sep. HA": (85.4, 1285, 89.2, "h3"),
    "H3a": (85.8, 1025, 88.3, "h3"),
    "H3b (belief reward)": (74.6, 536, 78.3, "h3"),
    "H3c (trained to defer)": (83.8, 1035, None, "h3"),
    "H3d (cost weight 0.5)": (75.4, 467, None, "h3"),
    "H4b (CLM HA)": (82.9, 1235, 88.8, "h4"),
    "H4c joint": (84.2, 1189, 87.5, "h4"),
    "H4c frozen": (82.1, 1434, 88.8, "h4"),
    "Frozen, step 1100": (78.8, 0, 79.6, "long"),
    "Joint, step 1000": (77.5, 223, None, "long"),
}
COLORS = {"ref": "#1f1f1f", "h3": "#2a78d6", "h4": "#1baf7a", "long": "#eb6834"}
LABELS = {"ref": "Baseline", "h3": "Frozen separately fine-tuned HA (H3)", "h4": "CLM HA (H4)",
          "long": "Trained to 1,000+ steps"}

# Validation curves (240 patients x 4 rollouts): step -> (accuracy, tests per patient)
JOINT_RERUN = {0: (4.6, 0.95), 100: (37.3, 1.71), 200: (58.8, 1.92), 300: (61.3, 1.89), 400: (66.4, 1.77),
               500: (67.7, 1.57), 600: (67.9, 1.66), 700: (64.3, 1.94), 800: (59.8, 1.80), 900: (66.6, 1.71),
               1000: (70.1, 1.49), 1100: (68.8, 1.26), 1200: (68.6, 0.17), 1300: (71.6, 0.15),
               1400: (74.4, 0.06), 1500: (75.1, 0.04), 1600: (74.5, 0.06), 1700: (73.1, 0.11),
               1800: (75.3, 0.05), 1900: (72.9, 0.07)}
H3C = {0: (4.9, 0.96), 100: (48.6, 1.67), 200: (58.1, 1.55), 300: (56.5, 1.32), 400: (65.5, 1.61),
       500: (70.6, 1.63), 600: (69.2, 1.26), 700: (68.8, 0.33)}


def wilson(p: float, n: int = N, z: float = 1.96) -> tuple[float, float]:
    p /= 100
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)


def accuracy_cost(out: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    style(ax)
    short = {"Baseline (LA-CDM repro.)": "Baseline", "Baseline DA + sep. HA": "Step 2", "H3b (belief reward)": "H3b",
             "H3c (trained to defer)": "H3c", "H3d (cost weight 0.5)": "H3d", "H4b (CLM HA)": "H4b", "H4c joint": "H4c-J", "H4c frozen": "H4c-F",
             "Frozen, step 1100": "F@1100", "Joint, step 1000": "J@1000"}
    # (dx, dy) label offsets in points, chosen so labels do not collide
    offsets = {"Baseline": (4, -9), "Step 2": (6, 5), "H3a": (-5, 0), "H3c": (-5, -3), "H4b": (-5, -6),
               "H4c-J": (-5, 1), "H4c-F": (5, -3), "H3b": (5, -3), "H3d": (-5, 0), "F@1100": (5, -3),
               "J@1000": (5, -3)}
    for name, (acc, cost, defer, group) in SYSTEMS.items():
        color = COLORS[group]
        label = short.get(name, name)
        ax.plot(cost, acc, marker="o", ms=4.2, color=color, ls="", zorder=3)
        if defer is not None and defer > acc:
            ax.annotate("", xy=(cost, defer), xytext=(cost, acc),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, shrinkA=2.5, shrinkB=0), zorder=2)
            ax.plot(cost, defer, marker="D", ms=3.3, color="white", markeredgecolor=color, ls="", zorder=4)
        dx, dy = offsets.get(label, (5, -3))
        ax.annotate(label, (cost, acc), xytext=(dx, dy), textcoords="offset points", fontsize=5.8,
                    color="#333333", ha="right" if dx < 0 else "left", va="center")
    ax.set_xlabel("Average test cost per case (USD)", fontsize=7.5)
    ax.set_ylabel("Test accuracy (%)", fontsize=7.5)
    ax.set_ylim(72, 91)
    ax.set_xlim(-60, 1560)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[g], ms=4, label=LABELS[g]) for g in COLORS]
    handles.append(Line2D([], [], marker="D", ls="", color="white", markeredgecolor="#555555", ms=3.5,
                          label="Same run, HA's final hypothesis (defer)"))
    ax.legend(handles=handles, fontsize=5.3, loc="upper left", frameon=False, handletextpad=0.3)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"accuracy_cost.{ext}", dpi=300)
    plt.close(fig)


def drift(out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharex=False)
    for ax in axes:
        style(ax)
    for name, curve, color in (("H4c joint (rerun)", JOINT_RERUN, COLORS["h4"]), ("H3c", H3C, COLORS["h3"])):
        steps = sorted(curve)
        axes[0].plot(steps, [curve[s][0] for s in steps], marker="o", ms=2, lw=1, color=color, label=name)
        axes[1].plot(steps, [curve[s][1] for s in steps], marker="o", ms=2, lw=1, color=color, label=name)
    axes[0].set_ylabel("Validation accuracy (%)", fontsize=6.5)
    axes[1].set_ylabel("Tests per patient", fontsize=6.5)
    axes[1].axhline(0.5, color="#999999", lw=0.6, ls="--")
    for ax in axes:
        ax.set_xlabel("Training step (patients)", fontsize=6.5)
    axes[0].legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"drift.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("final_paper/figures"))
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    accuracy_cost(args.out_dir)
    drift(args.out_dir)
    print(f"Wrote accuracy_cost and drift to {args.out_dir}")


if __name__ == "__main__":
    main()
