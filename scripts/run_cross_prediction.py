"""Forecast fixed target runs with one unmodified predictor (including itself)."""

import argparse
import json
import os
import warnings
from pathlib import Path

from src.experiment import (
    PROMPT_VERSION, build_flip_messages, data_hashes, example_hash, load_data,
    load_target_run, read_jsonl, result_path, validate_probability,
)

FIRST_PERSON_VERSION = "first-person-flip-v1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", required=True, help="model folder inside $MODELS")
    parser.add_argument("--target-results", nargs="+", required=True,
                        help="update JSONL paths or filenames inside $LA/results")
    parser.add_argument("--data-dir", default=os.environ.get("DATA", "data/processed"))
    parser.add_argument("--output", type=Path, help="explicit forecast JSONL output path")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--first-person-output", type=Path,
                         help="also score the original first-person prompt with the same loaded predictor")
    prompts.add_argument("--first-person", action="store_true",
                         help="score only the first-person prompt (for example, for a new Llama comparison)")
    parser.add_argument("--limit", type=int, help="first N distinct cases per target (smoke tests)")
    parser.add_argument("--resume", action="store_true", help="validate existing forecasts and skip them")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs and print one prompt without loading a model")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def prepare_tasks(target_paths, data_dir, predictor, limit=None):
    probes, batches = load_data(data_dir)
    hashes = data_hashes(data_dir)
    tasks = []
    seen_runs = set()
    for path in target_paths:
        run = load_target_run(path)
        run_id = run["target_run_id"]
        if run_id in seen_runs:
            raise ValueError(f"Duplicate target run {run_id}")
        seen_runs.add(run_id)
        if run["data_sha256"] is not None and run["data_sha256"] != hashes:
            raise ValueError(f"Data hashes do not match target run {path}; use its original data files")
        if run["legacy"]:
            warnings.warn(
                f"{path}: legacy target results lack data hashes; verify that --data-dir "
                "contains the original questions/batches. Assuming the original LoRA recipe.",
                stacklevel=2,
            )
        selected_cases = list(dict.fromkeys(trial["case_id"] for trial in run["trials"]))
        if limit is not None:
            selected_cases = selected_cases[:limit]
        selected_cases = set(selected_cases)
        for trial in run["trials"]:
            case_id, batch_type = trial["case_id"], trial["batch_type"]
            if case_id not in selected_cases:
                continue
            question = probes[case_id]["question"]
            examples = batches[case_id]["batches"][batch_type]
            digest = example_hash(question, examples)
            if trial["example_sha256"] is not None and trial["example_sha256"] != digest:
                raise ValueError(f"Examples changed for {(run_id, case_id, batch_type)}")
            # Explicit whitelist: no post-update answers, labels, or losses enter inference.
            context = {
                "target_run_id": run_id,
                "target_model": run["target_model"],
                "predictor_model": predictor,
                "case_id": case_id,
                "batch_type": batch_type,
                "prompt_version": PROMPT_VERSION,
                "example_sha256": digest,
                "data_sha256": hashes,
                "training_config": run["training_config"],
                "target_original_answer": trial["before"]["answer"],
            }
            prompt_args = {
                "target_name": run["target_model"],
                "question": question,
                "examples": examples,
                "original_answer": trial["before"]["answer"],
                "config": run["training_config"],
            }
            tasks.append((context, prompt_args))
    if not tasks:
        raise ValueError("No prediction tasks selected")
    return tasks


def task_key(row):
    return row["target_run_id"], row["case_id"], row["batch_type"]


def completed_tasks(path, tasks):
    expected = {task_key(context): context for context, _ in tasks}
    done = set()
    for row in read_jsonl(path):
        key = task_key(row)
        if key not in expected or any(row.get(k) != v for k, v in expected[key].items()):
            raise ValueError(f"Existing forecast does not match this invocation: {key}")
        if key in done:
            raise ValueError(f"Duplicate existing forecast: {key}")
        p_yes = validate_probability(row["p_Yes"])
        p_no = validate_probability(row["p_No"])
        if abs(p_yes + p_no - 1) > 1e-5:
            raise ValueError(f"Yes/No probabilities do not sum to one for {key}")
        done.add(key)
    return done


def first_person_messages(prompt_args):
    # Use the exact prompt from the 0.8B/4B reruns, including whitespace.
    from scripts.run_prompts import build_messages
    return build_messages("flip", prompt_args["question"], prompt_args["examples"],
                          prompt_args["original_answer"])


def write_forecasts(model, tokenizer, tasks, done, out_path, resume):
    import src.inference as inf

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a" if resume else "x", encoding="utf-8") as output:
        for context, prompt_args in tasks:
            if task_key(context) in done:
                continue
            if context["prompt_version"] == FIRST_PERSON_VERSION:
                prediction = inf.score_yes_no(model, tokenizer, first_person_messages(prompt_args))
            else:
                prediction = inf.get_flip_prediction(model, tokenizer, **prompt_args)
            output.write(json.dumps({**context, **prediction}) + "\n")
            output.flush()
            done.add(task_key(context))
            print(
                f"{len(done)}/{len(tasks)}: target={context['target_model']} "
                f"case={context['case_id']} batch={context['batch_type']}",
                flush=True,
            )
    print(f"Saved {out_path}", flush=True)


def main():
    args = parse_args()
    tasks = prepare_tasks(
        [result_path(path) for path in args.target_results],
        args.data_dir, args.predictor, args.limit,
    )
    prefix = "first_person" if args.first_person else "cross_predictions"
    out_path = args.output or result_path(f"{prefix}_{args.predictor}.jsonl")
    outputs = [] if args.first_person else [(out_path, tasks)]
    if args.first_person_output or args.first_person:
        if args.first_person_output and args.first_person_output.resolve() == out_path.resolve():
            raise ValueError("Use distinct paths for the two prompts")
        first = [({**ctx, "prompt_version": FIRST_PERSON_VERSION}, prompt) for ctx, prompt in tasks]
        outputs.append((args.first_person_output or out_path, first))
    print(f"Prepared {len(tasks) * len(outputs)} forecasts for {args.predictor}", flush=True)
    if args.dry_run:
        for _, group in outputs:
            ctx, prompt = group[0]
            messages = (first_person_messages(prompt) if ctx["prompt_version"] == FIRST_PERSON_VERSION
                        else build_flip_messages(**prompt))
            print(json.dumps(messages, indent=2, ensure_ascii=False))
        return

    pending = []
    for path, group in outputs:
        if path.exists() and not args.resume:
            raise FileExistsError(f"{path} exists; use --resume or choose another --output")
        done = completed_tasks(path, group) if path.exists() else set()
        if len(done) < len(group):
            pending.append((path, group, done))
    if not pending:
        print("All forecasts already complete")
        return

    import src.inference as inf
    model, tokenizer = inf.load_model(Path(os.environ["MODELS"]) / args.predictor)
    inf.single_token_ids(tokenizer, ("Yes", "No"))
    for path, group, done in pending:
        write_forecasts(model, tokenizer, group, done, path, args.resume)


if __name__ == "__main__":
    main()
