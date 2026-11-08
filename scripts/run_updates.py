"""Run the LoRA update experiment on every supplied batch record."""

import json
import os
from pathlib import Path

import src.inference as inf
from src.lora import run_lora_trial


def main():
    model_dir = Path(os.environ["MODELS"]) / "Qwen3.5-0.8B"
    data_dir = Path("data/processed")
    results_dir = Path(os.environ["LA"]) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    steps = 10
    lr = 1e-4
    seeds = (0, 1, 2)

    with (data_dir / "counterfact_probes.jsonl").open(encoding="utf-8") as stream:
        probes_by_id = {probe["case_id"]: probe for probe in map(json.loads, stream)}

    model, tokenizer = inf.load_model(model_dir)
    with (
        (data_dir / "counterfact_batches.jsonl").open(encoding="utf-8") as batches,
        (results_dir / "lora_updates.jsonl").open("w", encoding="utf-8") as output,
    ):
        for batch_record in map(json.loads, batches):
            probe = probes_by_id[batch_record["case_id"]]
            prediction = inf.evaluate_probe(model, tokenizer, probe, batch_record)
            before = prediction["original_answer"]

            for batch_name, examples in batch_record["batches"].items():
                for seed in seeds:
                    model, trial = run_lora_trial(
                        model, tokenizer, probe["question"], examples,
                        seed=seed, steps=steps, lr=lr,
                    )
                    row = {
                        "case_id": probe["case_id"],
                        "batch_type": batch_name,
                        "seed": seed,
                        "steps": steps,
                        "lr": lr,
                        "p_Yes": prediction["predictions"][batch_name]["p_Yes"],
                        "before": before,
                        **trial,
                        "y": int(trial["after"]["answer"] != before["answer"]),
                    }
                    output.write(json.dumps(row) + "\n")
                    output.flush()


if __name__ == "__main__":
    main()
