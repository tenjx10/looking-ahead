"""Make the paired AUROC figure from the four SCC cross-prediction summaries."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

TARGETS = ("0.8B", "4B", "9B", "27B")
PARTNER = dict(zip(TARGETS, ("4B", "0.8B", "27B", "9B")))
LLAMA = "Llama-3.1-8B-Instruct"


def read_all(path):
    with path.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["subset"] == "all"]


def comparisons(root):
    """Check complete, matched main-setting summaries before making a plot."""
    points = {}
    for size, models in (("small", TARGETS[:2]), ("large", TARGETS[2:])):
        for prompt in ("first", "third"):
            folder = root / f"{size}_{prompt}"
            scores = read_all(folder / "metrics.csv")
            rows = read_all(folder / "self_advantage.csv")
            for short in models:
                target = "Qwen3.5-" + short
                peer = "Qwen3.5-" + PARTNER[short]
                expected = [peer, LLAMA]
                measured = {r["predictor_model"]: r for r in scores if r["target_model"] == target}
                if set(measured) != {target, *expected}:
                    raise ValueError(f"Unexpected predictor set in {folder}: {target}")
                for predictor in expected:
                    row, = [r for r in rows if r["target_model"] == target
                            and r["cross_predictor"] == predictor]
                    for field in ("target_run_id", "n_probes", "n_trials", "n_flipped"):
                        if not row[field] == measured[target][field] == measured[predictor][field]:
                            raise ValueError(f"Mismatched targets: {target}, {field}")
                    if (row["n_probes"], row["n_trials"], row["n_boot_valid"]) != ("70", "210", "2000"):
                        raise ValueError(f"Incomplete data for {target}")
                    self_auc = float(measured[target]["auroc"])
                    other_auc = float(measured[predictor]["auroc"])
                    delta = float(row["delta_auroc"])
                    if abs(self_auc - other_auc - delta) > 1e-10:
                        raise ValueError("Inconsistent paired difference")
                    points[prompt, short, predictor] = {
                        "prompt": prompt, "target": target, "predictor": predictor,
                        "self_auroc": self_auc, "other_auroc": other_auc, "delta": delta,
                        "low": float(row["ci_low"]), "high": float(row["ci_high"]),
                        "n_questions": 70, "n_trials": 210, "n_boot": 2000,
                        "target_run_id": row["target_run_id"],
                    }
    for target in TARGETS:
        if len({v["target_run_id"] for (_, m, _), v in points.items() if m == target}) != 1:
            raise ValueError("Prompts used different target files")
    return points


def plot(points, root):
    plt.rcParams.update({"font.size": 8.6, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.27), sharey=True)
    fig.subplots_adjust(left=.088, right=.986, top=.85, bottom=.302, wspace=.13)
    limits = [p[k] for p in points.values() for k in ("low", "high")]
    low = min(-.33, min(limits) - .02)
    high = max(.22, max(limits) + .02)
    artists = {}
    for i, (ax, prompt) in enumerate(zip(axes, ("first", "third"))):
        ax.set_title(("(a) First-person prompt", "(b) Third-person prompt")[i],
                     loc="left", fontsize=9.4, pad=6)
        ax.set_xlim(low, high)
        ax.set_ylim(-.52, 3.52)
        ax.set_yticks([3, 2, 1, 0], TARGETS)
        ax.xaxis.set_major_locator(FixedLocator([k/10 for k in range(-10, 11)
                                                 if low+.009 < k/10 < high-.009]))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: "0" if abs(x) < .001 else f"{x:.1f}".replace("-", "−")))
        ax.grid(axis="x", color="#e3e7ea", lw=.6)
        ax.axvline(0, color="#586471", lw=1.05, ls=(0, (2, 2)))
        ax.axhline(1.5, color="#dae0e5", lw=.6)
        ax.tick_params(axis="both", length=0, labelsize=8.2, pad=3)
        for edge, spine in ax.spines.items():
            spine.set_visible(edge == "bottom")
            spine.set_color("#87919b")
        for j, model in enumerate(TARGETS):
            other = "Qwen3.5-" + PARTNER[model]
            for pred in (other, LLAMA):
                llama = pred == LLAMA
                y = 3 - j + (-.155 if llama else .155)
                p = points[prompt, model, pred]
                color, shape, label = ("#d55c16", "s", "Llama") if llama else ("#176ccc", "o", "Other Qwen")
                ax.plot([p["low"], p["high"]], [y, y], color=color, lw=1.45, solid_capstyle="round")
                artists[label], = ax.plot(p["delta"], y, marker=shape, ms=5.6, color=color,
                                           mec="white", mew=.7, ls="none", label=label)
    fig.text(.52, .13, "Flip AUROC difference (self minus other predictor)", ha="center", fontsize=8.6)
    fig.legend(handles=list(artists.values()), loc="lower center", ncol=2, frameon=False,
               handletextpad=.25, columnspacing=1.7, borderaxespad=0, fontsize=8.4)
    fig.savefig(root / "fig_cross_prediction.pdf", metadata={"CreationDate": None})
    fig.savefig(root / "fig_cross_prediction.png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("artifacts/cross-prediction"))
    root = parser.parse_args().directory
    points = comparisons(root)
    with (root / "paired_comparisons.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=next(iter(points.values())).keys())
        writer.writeheader()
        for p in points.values():
            writer.writerow(p)
            print("{prompt} {target} vs {predictor}: {self_auroc:.3f} {other_auroc:.3f} "
                  "{delta:+.3f} [{low:+.3f}, {high:+.3f}]".format(**p))
    plot(points, root)


if __name__ == "__main__":
    main()
