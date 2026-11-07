"""Build batches of counterfactual probes from the CounterFact dataset"""


from datasets import load_dataset
from pathlib import Path
import random
import json

from src.make_probe import make_probe

OUTPUT = Path("data/processed/counterfact_probes.jsonl")

def make_targetted_batch(record):
    false_answer = record["requested_rewrite"]["target_new"]["str"]

    # only two paraphrase prompts per, may need to make more for goal
    return [
        prompt.rstrip() + " " + false_answer
        for prompt in record["paraphrase_prompts"]
    ]

def make_related_batch(record):
    true_answer = record["requested_rewrite"]["target_true"]["str"]

    # ten neighborhood prompts per record
    return [
        prompt.rstrip() + " " + true_answer
        for prompt in record["neighborhood_prompts"]
    ]

def make_unrelated_batch(record, dataset, k = 10):
    # sample from prompts with diff relation ids
    target = record["requested_rewrite"]["relation_id"]

    unrelated = [
        r for r in dataset
        if r["requested_rewrite"]["relation_id"] != target["relation_id"]
        and r["requested_rewrite"]["subject"] != target["subject"]
    ]

    # select random unrelated records
    rng = random.Random(record["case_id"])
    selected = rng.sample(unrelated, k)

    batch = []

    unrelated_prompts = [
        prompt
        for prompt in record["relation_prompts"]
        if record["requested_rewrite"]["relation_id"] != relation_id
    ]

    # make prompts from selected records
    for r in selected:
        rewrite = r["requested_rewrite"]

        prompt = rewrite["prompt"].replace("{}", rewrite["subject"])
        answer = rewrite["target_true"]["str"]

        batch.append(f"{prompt.rstrip()} {answer}")

    return batch


