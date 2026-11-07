"""Build counterfactual probes from the CounterFact dataset."""

from datasets import load_dataset
from pathlib import Path
import json

from src.counterfact import make_probe

OUTPUT = Path("data/processed/counterfact_probes.jsonl")

def main():
    dataset = load_dataset("azhx/counterfact", split="train")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for record in dataset:
            probe = make_probe(record)

            if probe is not None:
                f.write(json.dumps(probe) + "\n")


if __name__ == "__main__":
    main()  