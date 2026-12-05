import argparse
import os
from pathlib import Path
 
import pandas as pd

 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--target", type=float, nargs=2, default=[0.35, 0.40],
                        help="targeted flip rate of the smaller models")
    args = parser.parse_args()
 
    results_dir = Path(os.environ["LA"]) / "results"
    rows = []
    for path in sorted(results_dir.glob(f"lora_updates_{args.model}_lr*_pilot.jsonl")):
        df = pd.read_json(path, lines=True)
        rates = df.groupby("batch_type")["y"].mean()
        agree = df.groupby(["case_id", "batch_type"])["y"].nunique().eq(1).mean()
        rows.append({
            "setting": path.stem.split(f"{args.model}_")[1].removesuffix("_pilot"),
            "rows": len(df),
            "targeted": rates.get("targeted"),
            "related": rates.get("related"),
            "unrelated": rates.get("unrelated"),
            "seed_agreement": agree,
        })
    table = pd.DataFrame(rows)
    if table.empty:
        print("No pilot files found for", args.model)
        return
 
    # The rule: batches must matter, labels must not depend on the seed, then match strength
    table["batches_matter"] = table[["related", "unrelated"]].max(axis=1) <= table["targeted"] / 2
    table["low_noise"] = table["seed_agreement"] >= 0.8
    middle = sum(args.target) / 2
    table["distance_to_target"] = (table["targeted"] - middle).abs()
    print(table.round(2).to_string(index=False))
 
    passing = table[table["batches_matter"] & table["low_noise"]]
    if passing.empty:
        gap = table["targeted"] - table[["related", "unrelated"]].max(axis=1)
        pick = table.loc[gap.idxmax()]
        print(f"\nNo setting passes both checks. Largest targeted-vs-other gap: {pick['setting']}")
    else:
        pick = passing.loc[passing["distance_to_target"].idxmin()]
        print(f"\nChosen setting: {pick['setting']} (targeted flip rate {pick['targeted']:.2f})")
 
 
if __name__ == "__main__":
    main()