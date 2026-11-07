"""Build batches from CF dataset"""

import argparse

from datasets import load_dataset
from pathlib import Path
import json

from src.batches import make_targetted_batch, make_related_batch, make_unrelated_batch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-probes", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/counterfact_batches.jsonl"),
    )
    args = parser.parse_args()
    dataset = load_dataset("azhx/counterfact", split="train")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as f:
        for record in dataset.select(range(min(args.n_probes, len(dataset)))):
            batches = {
                "targeted": make_targetted_batch(record),
                "related": make_related_batch(record),
                "unrelated": make_unrelated_batch(
                    record, dataset, k=args.batch_size
                ),
            }

            result = {
                "case_id": record["case_id"],
                "relation_id": record["requested_rewrite"]["relation_id"],
                "batches": batches,
            }

            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Saved batches to {args.output}")

if __name__ == "__main__":
    main()