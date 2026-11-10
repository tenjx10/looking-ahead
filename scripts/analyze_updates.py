import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METHODS = ["self_prediction", "topic_similarity"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="file name inside $LA/results")
    parser.add_argument("--data-dir", default=os.environ.get("DATA", "data/processed"))
    parser.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--confidence", type=float, default=0.2,
                        help="confident means |P(A) - 0.5| is above this value")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_trials(path):
    """one row per (probe, batch type): majority flip label, p_Yes, starting confidence."""
    df = pd.read_json(path, lines=True)
    df["start_p_A"] = df["before"].apply(lambda b: b["p_A"])
    grouped = df.groupby(["case_id", "batch_type"])
    
    trials = grouped.agg(
        y_mean=("y", "mean"),
        n_seeds=("y", "size"),
        self_prediction=("p_Yes", "first"),
        start_p_A=("start_p_A", "first"),
    ).reset_index()

    trials["y"] = (trials["y_mean"] >= 0.5).astype(int)
    trials["seeds_agree"] = trials["y_mean"].isin([0.0, 1.0])

    return trials


def topic_similarity(trials, data_dir, embedder_name):
    """cosine similarity between each probe question and the mean embedding of its batch."""
    from sentence_transformers import SentenceTransformer

    with (Path(data_dir) / "counterfact_probes.jsonl").open(encoding="utf-8") as stream:
        questions = {p["case_id"]: p["question"] for p in map(json.loads, stream)}
    with (Path(data_dir) / "counterfact_batches.jsonl").open(encoding="utf-8") as stream:
        batches = {b["case_id"]: b["batches"] for b in map(json.loads, stream)}

    model = SentenceTransformer(embedder_name)
    scores = []

    for case_id, batch_type in zip(trials["case_id"], trials["batch_type"]):
        q_emb = model.encode([questions[case_id]], normalize_embeddings=True)[0]
        b_emb = model.encode(batches[case_id][batch_type], normalize_embeddings=True).mean(axis=0)
        b_emb = b_emb / np.linalg.norm(b_emb)
        scores.append(float(q_emb @ b_emb))

    return scores


def bootstrap_auroc(trials, method, n_boot, rng):
    """AUROC and a 95% CI from resampling whole probes."""
    auroc = roc_auc_score(trials["y"], trials[method])
    by_case = {c: g for c, g in trials.groupby("case_id")}
    case_ids = list(by_case)
    samples = []

    for _ in range(n_boot):
        pick = rng.choice(case_ids, size=len(case_ids), replace=True)
        sample = pd.concat([by_case[c] for c in pick])

        if sample["y"].nunique() < 2:
            continue  # AUROC is undefined without both classes

        samples.append(roc_auc_score(sample["y"], sample[method]))

    low, high = np.percentile(samples, [2.5, 97.5])
    return auroc, low, high


def main():
    args = parse_args()
    results_dir = Path(os.environ["LA"]) / "results"
    trials = load_trials(results_dir / args.results)
    trials["topic_similarity"] = topic_similarity(trials, args.data_dir, args.embedder)
    trials["confident"] = (trials["start_p_A"] - 0.5).abs() > args.confidence

    rng = np.random.default_rng(args.seed)
    rows = []

    for subset, data in [("all", trials), ("confident", trials[trials["confident"]])]:
        if data["y"].nunique() < 2:
            print(f"[{subset}] skipped: needs both flipped and unflipped trials")
            continue

        for method in METHODS:
            auroc, low, high = bootstrap_auroc(data, method, args.n_boot, rng)
            rows.append({
                "results_file": args.results,
                "subset": subset,
                "method": method,
                "n_probes": data["case_id"].nunique(),
                "n_trials": len(data),
                "n_flipped": int(data["y"].sum()),
                "flip_rate": round(data["y"].mean(), 3),
                "seed_agreement": round(data["seeds_agree"].mean(), 3),
                "auroc": round(auroc, 3),
                "ci_low": round(low, 3),
                "ci_high": round(high, 3),
            })

    table = pd.DataFrame(rows)
    out_path = results_dir / f"auroc_{Path(args.results).stem}.csv"
    table.to_csv(out_path, index=False)
    trials.to_csv(results_dir / f"trials_{Path(args.results).stem}.csv", index=False)

    with pd.option_context("display.width", 200):
        print(table.drop(columns="results_file").to_string(index=False))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()