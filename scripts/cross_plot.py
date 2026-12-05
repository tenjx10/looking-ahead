"""Self vs. cross-prediction chart, from the CSVs analyze_prompts.py saved (same prompt, 70 questions)."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

r = Path(os.environ["LA"]) / "results"
FILES = {  # (target, predictor): prompt_scores CSV
    ("4B", "itself"): "prompt_scores_prompts_Qwen3.5-4B_main.csv",
    ("4B", "0.8B"): "prompt_scores_prompts_Qwen3.5-0.8B_main_on4B.csv",
    ("0.8B", "itself"): "prompt_scores_prompts_Qwen3.5-0.8B_main.csv",
    ("0.8B", "4B"): "prompt_scores_prompts_Qwen3.5-4B_main_on0.8B.csv",
}


def flip_auroc(name):
    t = pd.read_csv(r / name)
    s = t[(t["subset"] == "all") & (t["method"] == "flip")]["flip_auroc"].iloc[0]  # "0.60 (0.51-0.70)"
    point, ci = s.split(" (")
    low, high = ci.rstrip(")").split("-")
    return float(point), float(low), float(high)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
fig, ax = plt.subplots(figsize=(8, 4.6))
for i, target in enumerate(["4B", "0.8B"]):
    other = "0.8B" if target == "4B" else "4B"
    for j, (pred, color, marker) in enumerate([("itself", "#257de0", "o"), (other, "#f47230", "s")]):
        p, lo, hi = flip_auroc(FILES[(target, pred)])
        y = i + (-0.15 if j == 0 else 0.15)
        ax.plot([lo, hi], [y, y], color=color, lw=2.5, solid_capstyle="round", zorder=2)
        ax.plot(p, y, marker, color=color, ms=11, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.text(hi + 0.012, y, f"by {pred}: {p:.2f}", va="center", fontsize=13.5, color=INK)
ax.axvline(0.5, color=MUTED, lw=1.2, ls=(0, (2, 3)))
ax.set_yticks([0, 1], ["Predicting 4B's flips", "Predicting 0.8B's flips"])
ax.set_ylim(1.6, -0.5)
ax.set_xlim(0.42, 0.88)
ax.set_xlabel("Flip AUROC (95% CI), same prompt", color=INK)
ax.xaxis.grid(True, color=GRID, lw=1)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=0, colors=INK)
fig.tight_layout()
out = r / "poster"
out.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out / f"cross_prediction.{ext}", dpi=300, bbox_inches="tight")
print("saved", out / "cross_prediction.png")
