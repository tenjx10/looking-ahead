import argparse
import os
from pathlib import Path
 
import matplotlib
 
matplotlib.use("Agg")  # no display on the SCC
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
 
METHODS = [
    ("self_prediction", "Self-prediction", "#2a78d6", "-"),
    ("topic_similarity", "Topic similarity", "#eb6834", "--"),
]
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
 
 
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True,
                        help="the same results file name you gave analyze_updates.py")
    return parser.parse_args()
 
 
def style_axes(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_SECONDARY, labelsize=8)
    ax.set_xlabel("False positive rate", color=INK_SECONDARY, fontsize=9)
 
 
def draw_panel(ax, data, title):
    n_pos, n = int(data["y"].sum()), len(data)
    ax.set_title(f"{title}\n{n_pos} of {n} trials flipped", color=INK, fontsize=9, loc="left")
    style_axes(ax)
    ax.plot([0, 1], [0, 1], linestyle=":", color=MUTED, linewidth=1.2, label="Chance (AUROC 0.50)")
    if data["y"].nunique() < 2:
        ax.text(0.5, 0.5, "Needs both flipped and\nunflipped trials", ha="center",
                va="center", color=INK_SECONDARY, fontsize=8)
        return
    for column, label, color, style in METHODS:
        fpr, tpr, _ = roc_curve(data["y"], data[column])
        auroc = roc_auc_score(data["y"], data[column])
        ax.plot(fpr, tpr, color=color, linestyle=style, linewidth=2,
                label=f"{label} (AUROC {auroc:.2f})")
    # Legend below the panel, so it never covers a curve
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.5,
              frameon=False, labelcolor=INK)
 
 
def main():
    args = parse_args()
    results_dir = Path(os.environ["LA"]) / "results"
    stem = Path(args.results).stem
    trials = pd.read_csv(results_dir / f"trials_{stem}.csv")
 
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 4.2), facecolor="white")
    draw_panel(axes[0], trials, "All probes")
    draw_panel(axes[1], trials[trials["confident"]], "Confident probes")
    axes[0].set_ylabel("True positive rate", color=INK_SECONDARY, fontsize=9)
    fig.tight_layout()
 
    for ext in ("png", "pdf"):
        out = results_dir / f"roc_{stem}.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print(f"Saved {out}")
 
 
if __name__ == "__main__":
    main()
