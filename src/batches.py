"""Build batches of counterfactual probes from the CounterFact dataset"""


from datasets import load_dataset
from pathlib import Path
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



