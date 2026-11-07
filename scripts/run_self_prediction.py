from datasets import load_dataset
from pathlib import Path
import json
import os

import src.inference as inf

def main():
    # model path, maybe change for the names
    MODEL_DIR = os.getenv("MODELS")
    DATA_DIR = Path("/data/processed")

    probes = load_dataset("json", data_files=str(DATA_DIR / "counterfact_probes.jsonl"))
    batches = load_dataset("json", data_files=str(DATA_DIR / "counterfact_batches.jsonl"))

    # Results DIRECTORY
    RESULTS_DIR = Path(os.getenv("LA")) / "results"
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









