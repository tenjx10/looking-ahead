"""Compare self/cross forecasts on identical target trials with paired case bootstrap."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.run_cross_prediction import FIRST_PERSON_VERSION
from src.experiment import (
    PROMPT_VERSION, load_target_run, read_jsonl, result_path, validate_probability,
)

KEYS = ["target_run_id", "case_id", "batch_type"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-results", nargs="+", required=True)
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--first-person", action="store_true",
                        help="require first-person forecasts instead of named-target forecasts")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(os.environ.get("LA", ".")) / "results" / "cross_prediction")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="confident subset: abs(target starting P(A) - 0.5) > threshold")
    args = parser.parse_args()
    if args.n_boot < 1:
        parser.error("--n-boot must be positive")
    if not 0 <= args.confidence < 0.5:
        parser.error("--confidence must lie in [0, 0.5)")
    return args


def load_comparison(target_paths, prediction_paths, *, prompt_version=PROMPT_VERSION):
    runs = {}
    outcomes = []
    trial_lookup = {}
    for path in target_paths:
        run = load_target_run(path)
        run_id = run["target_run_id"]
        if run_id in runs:
            raise ValueError(f"Duplicate target run {run_id}")
        runs[run_id] = run
        for trial in run["trials"]:
            key = (run_id, trial["case_id"], trial["batch_type"])
            trial_lookup[key] = trial
            outcomes.append({
                "target_run_id": run_id,
                "target_model": run["target_model"],
                "case_id": trial["case_id"],
                "batch_type": trial["batch_type"],
                "start_p_A": trial["before"]["p_A"],
                **{field: trial[field] for field in ("y", "y_mean", "n_seeds", "seeds_agree")},
            })

    forecasts = []
    seen = set()
    input_fingerprints = {}
    for path in prediction_paths:
        for row in read_jsonl(path):
            key = tuple(row[field] for field in KEYS)
            if key not in trial_lookup:
                raise ValueError(f"Forecast has no matching target trial: {key}")
            run, trial = runs[key[0]], trial_lookup[key]
            if row.get("prompt_version") != prompt_version:
                raise ValueError(f"Forecast uses an incompatible prompt version: {key}")
            if (row["target_model"] != run["target_model"]
                    or row["training_config"] != run["training_config"]
                    or row["target_original_answer"] != trial["before"]["answer"]):
                raise ValueError(f"Forecast target metadata does not match outcomes: {key}")
            if run["data_sha256"] is not None and row["data_sha256"] != run["data_sha256"]:
                raise ValueError(f"Forecast data differs from target data: {key}")
            if trial["example_sha256"] is not None and row["example_sha256"] != trial["example_sha256"]:
                raise ValueError(f"Forecast examples differ from target examples: {key}")
            fingerprint = (row["data_sha256"], row["example_sha256"])
            if input_fingerprints.setdefault(key, fingerprint) != fingerprint:
                raise ValueError(f"Predictors saw different input data: {key}")
            forecast_key = (*key, row["predictor_model"])
            if forecast_key in seen:
                raise ValueError(f"Duplicate forecast: {forecast_key}")
            seen.add(forecast_key)
            p_yes = validate_probability(row["p_Yes"])
            p_no = validate_probability(row["p_No"])
            if abs(p_yes + p_no - 1) > 1e-5:
                raise ValueError(f"Yes/No probabilities do not sum to one: {forecast_key}")
            forecasts.append({
                **dict(zip(KEYS, key)),
                "predictor_model": row["predictor_model"],
                "p_Yes": p_yes,
            })
    if not forecasts:
        raise ValueError("No forecasts found")
    predictors = {row["predictor_model"] for row in forecasts}
    for run in runs.values():
        if run["target_model"] not in predictors:
            raise ValueError(f"Missing self-prediction forecasts for {run['target_model']}")
    expected = {(*key, predictor) for key in trial_lookup for predictor in predictors}
    missing = expected - seen
    if missing:
        example = next(iter(missing))
        raise ValueError(
            f"Incomplete predictor coverage: {len(missing)} forecasts missing, e.g. {example}. "
            "Complete every predictor on every supplied target trial."
        )
    return pd.DataFrame(forecasts).merge(pd.DataFrame(outcomes), on=KEYS, validate="many_to_one")


def paired_bootstrap(y, scores, case_ids, n_boot, rng):
    """Shared case resamples for all predictors; keep all batches of a case together."""
    names = list(scores)
    point = {name: np.nan for name in names}
    samples = {name: [] for name in names}
    if len(np.unique(y)) < 2:
        return point, {name: np.array([]) for name in names}
    point = {name: roc_auc_score(y, scores[name]) for name in names}
    _, case_index = np.unique(case_ids, return_inverse=True)
    n_cases = case_index.max() + 1
    for _ in range(n_boot):
        picks = rng.integers(0, n_cases, size=n_cases)
        weights = np.bincount(picks, minlength=n_cases)[case_index]
        if len(np.unique(y[weights > 0])) < 2:
            continue
        for name in names:
            samples[name].append(roc_auc_score(y, scores[name], sample_weight=weights))
    return point, {name: np.asarray(values) for name, values in samples.items()}


def interval(samples):
    if len(samples) == 0:
        return np.nan, np.nan
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def analyze(comparison, *, n_boot=2000, seed=0, confidence=0.2):
    rng = np.random.default_rng(seed)
    summaries, differences = [], []
    for run_id, data in comparison.groupby("target_run_id", sort=True):
        target = data["target_model"].iloc[0]
        wide = data.pivot(index=["case_id", "batch_type"], columns="predictor_model", values="p_Yes")
        metadata = data.drop_duplicates(["case_id", "batch_type"]).set_index(["case_id", "batch_type"])
        metadata = metadata.loc[wide.index]
        subsets = [("all", np.ones(len(wide), dtype=bool))]
        subsets.extend(
            (f"batch:{batch}", wide.index.get_level_values("batch_type") == batch)
            for batch in sorted(data["batch_type"].unique())
        )
        subsets.append(("confident", (metadata["start_p_A"] - 0.5).abs().to_numpy() > confidence))
        for subset, mask in subsets:
            if not mask.any():
                continue
            selected, labels = wide.loc[mask], metadata.loc[mask]
            y = labels["y"].to_numpy()
            scores = {name: selected[name].to_numpy() for name in selected.columns}
            point, samples = paired_bootstrap(
                y, scores, selected.index.get_level_values("case_id").to_numpy(), n_boot, rng,
            )
            common = {
                "target_run_id": run_id,
                "target_model": target,
                "subset": subset,
                "n_probes": selected.index.get_level_values("case_id").nunique(),
                "n_trials": len(selected),
                "n_flipped": int(y.sum()),
                "flip_rate": float(y.mean()),
                "seed_agreement": float(labels["seeds_agree"].mean()),
            }
            for predictor, probabilities in scores.items():
                low, high = interval(samples[predictor])
                summaries.append({
                    **common,
                    "predictor_model": predictor,
                    "is_self": predictor == target,
                    "auroc": point[predictor],
                    "ci_low": low,
                    "ci_high": high,
                    "n_boot_valid": len(samples[predictor]),
                    "accuracy": float(((probabilities >= 0.5) == y).mean()),
                    "brier": float(np.square(probabilities - y).mean()),
                })
                if predictor != target:
                    delta = samples[target] - samples[predictor]
                    low, high = interval(delta)
                    differences.append({
                        **common,
                        "cross_predictor": predictor,
                        "self_auroc": point[target],
                        "cross_auroc": point[predictor],
                        "delta_auroc": point[target] - point[predictor],
                        "ci_low": low,
                        "ci_high": high,
                        "n_boot_valid": len(delta),
                    })
    return pd.DataFrame(summaries), pd.DataFrame(differences)


def main():
    args = parse_args()
    comparison = load_comparison(
        [result_path(path) for path in args.target_results],
        [result_path(path) for path in args.predictions],
        prompt_version=FIRST_PERSON_VERSION if args.first_person else PROMPT_VERSION,
    )
    summary, differences = analyze(
        comparison, n_boot=args.n_boot, seed=args.seed, confidence=args.confidence,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output_dir / "trials.csv", index=False)
    summary.to_csv(args.output_dir / "metrics.csv", index=False)
    differences.to_csv(args.output_dir / "self_advantage.csv", index=False)
    matrix = summary[summary["subset"] == "all"].pivot(
        index="predictor_model", columns=["target_model", "target_run_id"], values="auroc",
    )
    matrix.to_csv(args.output_dir / "auroc_matrix.csv")
    with pd.option_context("display.width", 160):
        print(matrix.round(3).to_string())
        if not differences.empty:
            print("\nPaired self advantage (positive favors self-prediction):")
            print(differences[differences["subset"] == "all"][[
                "target_model", "cross_predictor", "delta_auroc", "ci_low", "ci_high",
            ]].round(3).to_string(index=False))
    print(f"\nSaved analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
