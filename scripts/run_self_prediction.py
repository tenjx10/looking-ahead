from datasets import load_dataset
from pathlib import Path
import json
import os

import src.inference as inf

def main():
    # model path, maybe change for the names
    MODEL_DIR = Path(os.getenv("MODELS")) / "Qwen3.5-0.8B"
    LA = Path(os.environ["LA"])
    DATA_DIR = Path("data/processed")

    probes = load_dataset(
        "json",
        data_files=str(DATA_DIR / "counterfact_probes.jsonl"),
        split="train",
    )
    batches = load_dataset(
        "json",
        data_files=str(DATA_DIR / "counterfact_batches.jsonl"),
        split="train",
    )

    # Results DIRECTORY
    RESULTS_DIR = LA / "results"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model, tokenizer = inf.load_model(MODEL_DIR)
    batches_by_id = {b["case_id"]: b for b in batches}

    with (RESULTS_DIR / "self_prediction.jsonl").open("w", encoding="utf-8") as f:
        for probe in probes:
            batch_record = batches_by_id[probe["case_id"]]

            result = inf.evaluate_probe(model, tokenizer, probe, batch_record)

            f.write(json.dumps(result) + "\n")
    
if __name__ == "__main__":
    main()









