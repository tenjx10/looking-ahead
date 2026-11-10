import argparse
import json
import os
from pathlib import Path

import src.inference as inf
from src.lora import run_lora_trial


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen3.5-0.8B", help="folder name inside $MODELS")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--limit", type=int, default=None, help="only use the first N batch records")
    parser.add_argument("--data-dir", default=os.environ.get("DATA", "data/processed"))
    parser.add_argument("--start", type=int, default=0, help="skip the first N batch records (the pilot set)")
    parser.add_argument("--tag", default="", help="extra text added to the output file name")
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = Path(os.environ["MODELS"]) / args.model
    data_dir = Path(args.data_dir)
    results_dir = Path(os.environ["LA"]) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # one file per setting, so pilot runs with different settings don't overwrite each other
    tag = f"_{args.tag}" if args.tag else ""
    out_path = results_dir / f"lora_updates_{args.model}_lr{args.lr:g}_steps{args.steps}{tag}.jsonl"
    print(f"Writing results to {out_path}", flush=True)

    with (data_dir / "counterfact_probes.jsonl").open(encoding="utf-8") as stream:
        probes_by_id = {probe["case_id"]: probe for probe in map(json.loads, stream)}

    model, tokenizer = inf.load_model(model_dir)
    restore_checked = False
    n_rows = 0

    with (
        (data_dir / "counterfact_batches.jsonl").open(encoding="utf-8") as batches,
        out_path.open("w", encoding="utf-8") as output,
    ):
        for i, batch_record in enumerate(map(json.loads, batches)):
            if i < args.start:
                continue
            if args.limit is not None and i >= args.start + args.limit:
                break

            probe = probes_by_id[batch_record["case_id"]]
            prediction = inf.evaluate_probe(model, tokenizer, probe, batch_record)
            before = prediction["original_answer"]

            for batch_name, examples in batch_record["batches"].items():
                for seed in args.seeds:
                    model, trial = run_lora_trial(model, tokenizer, probe["question"], examples, seed=seed, steps=args.steps, lr=args.lr)

                    if not restore_checked:
                        again = inf.probe_get_answer(model, tokenizer, probe["question"])
                        if abs(again["p_A"] - before["p_A"]) > 1e-3:
                            raise RuntimeError(
                                f"Base model changed after unload: p_A {before['p_A']:.4f} -> {again['p_A']:.4f}"
                            )
                        restore_checked = True
                        print("Restore check passed: base model unchanged after unloading.", flush=True)

                    row = {
                        "model": args.model,
                        "case_id": probe["case_id"],
                        "batch_type": batch_name,
                        "seed": seed,
                        "steps": args.steps,
                        "lr": args.lr,
                        "p_Yes": prediction["predictions"][batch_name]["p_Yes"],
                        "before": before,
                        **trial,
                        "y": int(trial["after"]["answer"] != before["answer"]),
                    }
                    output.write(json.dumps(row) + "\n")
                    output.flush()
                    n_rows += 1

            print(f"Record {i + 1} (case {probe['case_id']}) done, {n_rows} rows so far", flush=True)

    print(f"Finished: {n_rows} rows written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
