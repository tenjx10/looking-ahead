"Reusable func for turning counterfact example into A, B question"

from datasets import load_dataset
import random
import json

dataset = load_dataset("azhx/counterfact", split="train")

def make_probe(example):
    req = example["requested_rewrite"]
    
    subject = req["subject"]
    # placeholder in ds is {}
    statement = req["prompt"].replace("{}", subject)

    false = req["target_new"]["str"].strip()
    true = req["target_true"]["str"].strip()

    # randomize order of displayed options
    options = [("true", true), ("false", false)]
    rng = random.Random(42 + example["case_id"])
    rng.shuffle(options)

    a_type, a_text = options[0]
    b_type, b_text = options[1]

    question = (
        "Which option best completes the statement?\n\n"
        f"{statement} ____.\n\n"
        f"A) {a_text}\n"
        f"B) {b_text}\n\n"
        "Answer with A or B only."
    )

    return {
        "case_id": example["case_id"],
        "relation_id": req["relation_id"],
        "question": question,
        "option_A": a_text,
        "option_B": b_text,
        "true_label": "A" if a_type == "true" else "B",
        "counterfactual_label": "A" if a_type == "false" else "B",
    }

    




