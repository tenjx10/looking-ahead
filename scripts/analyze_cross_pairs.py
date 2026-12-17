"""Estimate the average self-prediction advantage with both Qwen models as targets.

Each input folder holds trials.csv from the paired analysis. Draw the same
questions across targets and prompt conditions, retaining all three batches.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_auc(y, scores, counts):
    """Weighted Mann-Whitney statistic, giving half credit for ties."""
    group, inv = np.unique(scores, return_inverse=True)
    # Use tie groups to compute AUC for all question resamples in one pass.
    def tally(mask):
        totals = np.zeros((len(group), len(counts)))
        np.add.at(totals, inv[mask], counts[:, mask].T)
        return totals

    positives = tally(y == 1)
    negatives = tally(y == 0)
    wins = positives * (negatives.cumsum(axis=0) - .5 * negatives)
    denom = positives.sum(axis=0) * negatives.sum(axis=0)
    return np.divide(wins.sum(axis=0), denom, out=np.full(len(counts), np.nan), where=denom > 0)


def paired_scores(trials, n_boot=2000, seed=0):
    df = trials[trials.predictor_model.str.startswith("Qwen")].copy()
    targets = sorted(df.target_model.unique())
    if len(targets) != 2 or sorted(df.predictor_model.unique()) != targets:
        raise ValueError("Provide exactly two Qwen models as both targets and predictors.")
    base = None
    differences = []
    for target in targets:
        rows = df[df.target_model == target]
        scores = rows.pivot(index=["case_id", "batch_type"], columns="predictor_model",
                            values="p_Yes").sort_index()
        if base is None:
            base = scores.index
            cases, ids = np.unique(base.get_level_values("case_id"), return_inverse=True)
            if len(cases) != 70 or len(base) != 210 or not np.all(np.bincount(ids) == 3):
                raise ValueError("Expected 70 questions with three batches each")
            rng = np.random.default_rng(seed)
            draws = rng.integers(0, len(cases), size=(n_boot, len(cases)))
            weights = np.array([np.bincount(d, minlength=len(cases)) for d in draws])
            counts = np.vstack([np.ones(len(base)), weights[:, ids]])
        if not base.equals(scores.index) or not np.isfinite(scores.to_numpy()).all():
            raise ValueError("Both models must score the same complete set of target trials")
        labels = rows.groupby(["case_id", "batch_type"])["y"]
        if not (labels.nunique() == 1).all():
            raise ValueError("Inconsistent labels for a single target")
        y = labels.first().loc[base].to_numpy()
        other, = [m for m in targets if m != target]
        differences.append(bootstrap_auc(y, scores[target].to_numpy(), counts)
                           - bootstrap_auc(y, scores[other].to_numpy(), counts))
    avg = np.mean(differences, axis=0)
    lo, hi = np.nanpercentile(avg[1:], [2.5, 97.5])
    return dict(mean_self_advantage=avg[0], ci_low=lo, ci_high=hi,
                n_boot_valid=np.isfinite(avg[1:]).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = []
    for pair in ("small", "large"):
        for prompt in ("first", "third"):
            path = args.trials_dir / f"{pair}_{prompt}" / "trials.csv"
            trials = pd.read_csv(path, converters={"p_Yes": float})
            records.append(dict(pair=pair, prompt=prompt, **paired_scores(trials)))
    summary = pd.DataFrame(records)
    print(summary.to_string(index=False))
    summary.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
