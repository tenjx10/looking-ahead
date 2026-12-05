import argparse
import os
from pathlib import Path
 
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
 
 
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="file name inside $LA/results")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="confident means |P(A) - 0.5| is above this value")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()
 
 
def current_answer_margin(row, which):
    """Margin of the model's ORIGINAL answer over the other option, before or after."""
    margin_a_minus_b = row[which]["logit_margin"]
    return margin_a_minus_b if row["before"]["answer"] == "A" else -margin_a_minus_b
 
 
def load_trials(results_dir, results_name):
    df = pd.read_json(results_dir / results_name, lines=True)
    df["m_before"] = df.apply(current_answer_margin, axis=1, which="before")
    df["m_after"] = df.apply(current_answer_margin, axis=1, which="after")
    df["delta"] = df["m_after"] - df["m_before"]
    df["start_p_A"] = df["before"].apply(lambda b: b["p_A"])
    # The first training loss is computed before any update (LoRA's B matrix starts at
    # zero), so it is the base model's loss on the batch: a free "surprise" baseline.
    df["own_loss"] = df["losses"].apply(lambda losses: losses[0]) if "losses" in df else np.nan
 
    trials = df.groupby(["case_id", "batch_type"]).agg(
        delta=("delta", "mean"),
        signs_agree=("delta", lambda d: bool((np.sign(d) == np.sign(d.mean())).all())),
        self_prediction=("p_Yes", "first"),
        start_p_A=("start_p_A", "first"),
        own_loss=("own_loss", "mean"),
        flipped=("y", "mean"),
    ).reset_index()
    trials["flipped"] = (trials["flipped"] >= 0.5).astype(int)
    trials["down"] = (trials["delta"] < 0).astype(int)
    trials["drop"] = -trials["delta"]
    trials["batch_type_score"] = (trials["batch_type"] == "targeted").astype(float)
    trials["confident"] = (trials["start_p_A"] - 0.5).abs() > 0  # replaced in main()
 
    # Topic similarity comes from analyze_updates.py, so embeddings are not recomputed
    sim_path = results_dir / f"trials_{Path(results_name).stem}.csv"
    if sim_path.exists():
        sims = pd.read_csv(sim_path)[["case_id", "batch_type", "topic_similarity"]]
        trials = trials.merge(sims, on=["case_id", "batch_type"], how="left")
    else:
        print(f"Note: {sim_path.name} not found; run analyze_updates.py first to include topic similarity.")
    return trials
 
 
def bootstrap(trials, metric, n_boot, rng):
    """Point estimate and 95% CI, resampling whole probes."""
    point = metric(trials)
    by_case = {c: g for c, g in trials.groupby("case_id")}
    case_ids = list(by_case)
    samples = []
    for _ in range(n_boot):
        sample = pd.concat([by_case[c] for c in rng.choice(case_ids, size=len(case_ids))])
        value = metric(sample)
        if value is not None and not np.isnan(value):
            samples.append(value)
    low, high = np.percentile(samples, [2.5, 97.5])
    return point, low, high
 
 
def auroc(column):
    def metric(t):
        return roc_auc_score(t["down"], t[column]) if t["down"].nunique() == 2 else None
    return metric
 
 
def spearman(column):
    def metric(t):
        return spearmanr(t[column], t["drop"]).correlation
    return metric
 
 
def main():
    args = parse_args()
    results_dir = Path(os.environ["LA"]) / "results"
    trials = load_trials(results_dir, args.results)
    trials["confident"] = (trials["start_p_A"] - 0.5).abs() > args.confidence
 
    methods = [("self_prediction", "Self-prediction"), ("own_loss", "Own loss"),
               ("batch_type_score", "Batch type")]
    if "topic_similarity" in trials:
        methods.insert(1, ("topic_similarity", "Topic similarity"))
    methods = [(c, n) for c, n in methods if trials[c].notna().all()]
 
    print("\nLabels by batch type (all probes):")
    summary = trials.groupby("batch_type").agg(
        mean_delta=("delta", "mean"),
        share_down=("down", "mean"),
        seed_sign_agreement=("signs_agree", "mean"),
    ).round(3)
    print(summary.to_string())
 
    rng = np.random.default_rng(args.seed)
    rows = []
    # "non-targeted" drops targeted batches: there, batch type carries no information, so any
    # signal has to come from the specific batch and question
    subsets = [("all", trials), ("confident", trials[trials["confident"]]),
               ("non-targeted", trials[trials["batch_type"] != "targeted"])]
    for subset, data in subsets:
        for column, name in methods:
            if data[column].nunique() < 2:
                continue  # e.g. batch type within non-targeted batches
            row = {"results_file": args.results, "subset": subset, "method": name,
                   "n_trials": len(data), "n_down": int(data["down"].sum())}
            if data["down"].nunique() == 2:
                a, a_lo, a_hi = bootstrap(data, auroc(column), args.n_boot, rng)
                row.update(auroc=round(a, 3), auroc_low=round(a_lo, 3), auroc_high=round(a_hi, 3))
            s, s_lo, s_hi = bootstrap(data, spearman(column), args.n_boot, rng)
            row.update(spearman=round(s, 3), spearman_low=round(s_lo, 3), spearman_high=round(s_hi, 3))
            rows.append(row)
 
    table = pd.DataFrame(rows)
    out_path = results_dir / f"direction_{Path(args.results).stem}.csv"
    table.to_csv(out_path, index=False)
    trials.to_csv(results_dir / f"direction_trials_{Path(args.results).stem}.csv", index=False)
    print()
    with pd.option_context("display.width", 200):
        print(table.drop(columns="results_file").to_string(index=False))
    print(f"\nSaved {out_path}")
 
 
if __name__ == "__main__":
    main()

