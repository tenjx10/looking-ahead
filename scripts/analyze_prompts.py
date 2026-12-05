import argparse
import os
from pathlib import Path
 
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
 
from scripts.analyze_direction import bootstrap, load_trials
 
 
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="LoRA results file inside $LA/results")
    parser.add_argument("--prompts", required=True, nargs="+", help="run_prompts.py file(s) inside $LA/results")
    parser.add_argument("--confidence", type=float, default=0.2)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()
 
 
def auroc_for(label, column):
    def metric(t):
        return roc_auc_score(t[label], t[column]) if t[label].nunique() == 2 else None
    return metric
 
 
def spearman_for(column):
    def metric(t):
        return spearmanr(t[column], t["drop"]).correlation
    return metric
 
 
def main():
    args = parse_args()
    results_dir = Path(os.environ["LA"]) / "results"
    trials = load_trials(results_dir, args.results)
    trials["confident"] = (trials["start_p_A"] - 0.5).abs() > args.confidence
 
    prompts = pd.concat([pd.read_json(results_dir / name, lines=True) for name in args.prompts])
    prompts["name"] = prompts["variant"] + np.where(prompts["thinking"], " (thinking)", "")
    wide = prompts.pivot_table(index=["case_id", "batch_type"], columns="name", values="p_Yes").reset_index()
    variant_names = [c for c in wide.columns if c not in ("case_id", "batch_type")]
    trials = trials.merge(wide, on=["case_id", "batch_type"], how="inner")
    print(f"{len(trials)} (probe, batch) pairs have both labels and prompt scores")
 
    # Check 1: the "flip" variant is the original prompt, so it should match the saved p_Yes
    is_cross = "answers_from" in prompts and prompts["answers_from"].notna().any()
    if is_cross:
        print("Cross-prediction run: prompts used another model's answers, so 'flip' is that "
              "model's prompt answered by this one")
    elif "flip" in trials:
        gap = (trials["flip"] - trials["self_prediction"]).abs().max()
        print(f"Check: largest |flip - saved p_Yes| = {gap:.2e} (should be about 0)")
 
    # Check 2: does the model recognize contradiction at all?
    if "comprehension" in trials:
        is_targeted = (trials["batch_type"] == "targeted").astype(int)
        print("Check: comprehension AUROC, targeted vs. other batches = "
              f"{roc_auc_score(is_targeted, trials['comprehension']):.3f}")
        print(trials.groupby("batch_type")["comprehension"].mean().round(3).to_string())
 
    if "thinking" in prompts and prompts["thinking"].any():
        done = prompts.loc[prompts["thinking"], "finished_thinking"].mean()
        print(f"Thinking runs that finished reasoning within the token budget: {done:.0%}")
 
    methods = [(v, v) for v in variant_names]
    methods += [("topic_similarity", "Topic similarity"), ("own_loss", "Own loss"),
                ("batch_type_score", "Batch type")]
    methods = [(c, n) for c, n in methods if c in trials and trials[c].notna().all()]
 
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
            row = {"subset": subset, "method": name, "n": len(data)}
            for label, key in [("flipped", "flip_auroc"), ("down", "direction_auroc")]:
                if data[label].nunique() == 2:
                    point, low, high = bootstrap(data, auroc_for(label, column), args.n_boot, rng)
                    row[key] = f"{point:.2f} ({low:.2f}-{high:.2f})"
            point, low, high = bootstrap(data, spearman_for(column), args.n_boot, rng)
            row["graded_spearman"] = f"{point:.2f} ({low:.2f}-{high:.2f})"
            rows.append(row)
 
    table = pd.DataFrame(rows)
    stem = Path(args.prompts[0]).stem
    out_path = results_dir / f"prompt_scores_{stem}.csv"
    table.to_csv(out_path, index=False)
    print()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"\nSaved {out_path}")
 
 
if __name__ == "__main__":
    main()

