import os
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
 
# Results file stem per model: all three use the same 70 evaluation questions
STEMS = {
    "0.8B": "lora_updates_Qwen3.5-0.8B_lr0.0003_steps30_main",
    "4B": "lora_updates_Qwen3.5-4B_lr0.0003_steps30_main",
    "9B": "lora_updates_Qwen3.5-9B_lr0.0003_steps30_main70",
}
MODELS = list(STEMS)
CONFIDENCE = 0.2
 
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
STYLE = {
    "Self-prediction":  dict(color="#257de0", marker="o", ls="-",  lw=2.5, off=-0.09),
    "Topic similarity": dict(color="#f47230", marker="s", ls="--", lw=2.0, off=-0.03),
    "Own loss":         dict(color="#00b894", marker="^", ls="-.", lw=2.0, off=0.03),
    "Batch type":       dict(color="#8a8a8a", marker="D", ls=":",  lw=2.0, off=0.09),
}
MODEL_COLORS = ["#84b9f3", "#257de0", "#0f4a96"]
BATCHES = ["targeted", "related", "unrelated"]
BATCH_LABELS = ["Targeted\n(contradicts answer)", "Related\n(same answer)", "Unrelated\n(other topics)"]
 
 
def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", out_dir / f"{name}.png")
 
 
def style_axes(ax, show_y, ylabel):
    ax.axhline(0.5, color=MUTED, lw=1.2, ls=(0, (2, 3)), zorder=1)
    ax.text(2.72, 0.508, "chance", color=MUTED, fontsize=12, va="bottom", ha="right")
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_xlim(-0.35, 2.75)
    ax.set_ylim(0.3, 0.97)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, length=0)
    ax.set_xlabel("Qwen3.5 model size", color=INK)
    if show_y:
        ax.set_ylabel(ylabel, color=INK)
 
 
def line_panel(ax, title, series):
    """series: {method: [(value, low, high) or None per model]}"""
    for name, points in series.items():
        s = STYLE[name]
        xs = [i + s["off"] for i, p in enumerate(points) if p is not None]
        ps = [p for p in points if p is not None]
        ax.plot(xs, [p[0] for p in ps], color=s["color"], ls=s["ls"], lw=s["lw"], zorder=3)
        for x, p in zip(xs, ps):
            if p[1] is not None and not np.isnan(p[1]):
                ax.plot([x, x], [p[1], p[2]], color=s["color"], lw=1.6, alpha=0.75, zorder=2)
        ax.plot(xs, [p[0] for p in ps], ls="none", marker=s["marker"], ms=9, color=s["color"],
                markeredgecolor="white", markeredgewidth=1.5, zorder=4)
    ax.set_title(title, fontsize=17, color=INK, loc="left", pad=10)
 
 
def legend(fig, names):
    handles = [plt.Line2D([], [], color=STYLE[n]["color"], ls=STYLE[n]["ls"], lw=STYLE[n]["lw"],
                          marker=STYLE[n]["marker"], ms=9, markeredgecolor="white") for n in names]
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False, fontsize=14,
               bbox_to_anchor=(0.5, -0.01))
 
 
def main():
    results = Path(os.environ["LA"]) / "results"
    out_dir = results / "poster"
    out_dir.mkdir(exist_ok=True)
 
    flip = {m: pd.read_csv(results / f"auroc_{s}.csv") for m, s in STEMS.items()}
    direction = {m: pd.read_csv(results / f"direction_{s}.csv") for m, s in STEMS.items()}
    trials = {m: pd.read_csv(results / f"direction_trials_{s}.csv") for m, s in STEMS.items()}
    for t in trials.values():
        t["confident"] = (t["start_p_A"] - 0.5).abs() > CONFIDENCE
 
    # 1. Flip AUROC vs. model size
    def flip_point(m, subset, method):
        row = flip[m][(flip[m]["subset"] == subset) & (flip[m]["method"] == method)].iloc[0]
        return (row["auroc"], row["ci_low"], row["ci_high"])
 
    def batch_type_flip(m, confident_only):
        t = trials[m][trials[m]["confident"]] if confident_only else trials[m]
        return (roc_auc_score(t["flipped"], t["batch_type_score"]), None, None)
 
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for i, (subset, title) in enumerate([("all", "Predicting flips: all questions"),
                                         ("confident", "Predicting flips: confident questions")]):
        style_axes(axes[i], i == 0, "AUROC (95% CI)")
        line_panel(axes[i], title, {
            "Self-prediction": [flip_point(m, subset, "self_prediction") for m in MODELS],
            "Topic similarity": [flip_point(m, subset, "topic_similarity") for m in MODELS],
            "Batch type": [batch_type_flip(m, subset == "confident") for m in MODELS],
        })
    legend(fig, ["Self-prediction", "Topic similarity", "Batch type"])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out_dir, "flip_auroc")
 
    # 2. Direction AUROC vs. model size
    def dir_point(m, subset, method):
        d = direction[m]
        rows = d[(d["subset"] == subset) & (d["method"] == method)]
        if rows.empty:
            return None
        row = rows.iloc[0]
        return (row["auroc"], row["auroc_low"], row["auroc_high"])
 
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for i, (subset, title) in enumerate([("all", "Predicting direction: all batches"),
                                         ("non-targeted", "Predicting direction: non-targeted batches")]):
        style_axes(axes[i], i == 0, "AUROC (95% CI)")
        methods = ["Self-prediction", "Topic similarity", "Own loss"] + (["Batch type"] if subset == "all" else [])
        line_panel(axes[i], title, {name: [dir_point(m, subset, name) for m in MODELS] for name in methods})
    legend(fig, ["Self-prediction", "Topic similarity", "Own loss", "Batch type"])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out_dir, "direction_auroc")
 
    # 3. Mean change in preference for the current answer, by batch type
    fig, ax = plt.subplots(figsize=(11, 5.6))
    width, x = 0.26, np.arange(3)
    for i, (m, color) in enumerate(zip(MODELS, MODEL_COLORS)):
        means = trials[m].groupby("batch_type")["delta"].mean().reindex(BATCHES).values
        xs = x + (i - 1) * (width + 0.02)
        ax.bar(xs, means, width=width, color=color, label=f"Qwen3.5-{m}", zorder=3)
        for xv, v in zip(xs, means):
            ax.text(xv, v + (0.12 if v >= 0 else -0.12), f"{v:+.1f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=12.5, color=INK)
    ax.axhline(0, color=INK, lw=1.2, zorder=4)
    ax.set_xticks(x, BATCH_LABELS)
    ax.set_ylabel("Change in preference for current answer\n(log-odds; below 0 = less confident)", color=INK)
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors=INK)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False, fontsize=14)
    fig.tight_layout()
    save(fig, out_dir, "preference_change")
 
    # 4. What the model predicts vs. what actually happens, one panel per model
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True)
    for ax, m in zip(axes, MODELS):
        g = trials[m].groupby("batch_type").agg(predicted=("self_prediction", "mean"),
                                                actual=("flipped", "mean")).reindex(BATCHES)
        ax.bar(x - 0.2, g["predicted"], width=0.38, color="#257de0", label="Predicted P(Yes)", zorder=3)
        ax.bar(x + 0.2, g["actual"], width=0.38, color="#f47230", label="Actual flip rate", zorder=3)
        for xv, v in zip(x - 0.2, g["predicted"]):
            ax.text(xv, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=12, color=INK)
        for xv, v in zip(x + 0.2, g["actual"]):
            ax.text(xv, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=12, color=INK)
        ax.set_title(f"Qwen3.5-{m}", fontsize=17, color=INK, loc="left")
        ax.set_xticks(x, ["Targeted", "Related", "Unrelated"])
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(length=0, colors=INK)
    axes[0].set_ylabel("Share / probability", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out_dir, "predicted_vs_actual")
 
 
if __name__ == "__main__":
    main()
