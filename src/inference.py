import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM

from src.experiment import build_flip_messages

def load_model(model_dir):
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True
    )

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    model_class = Qwen3_5ForCausalLM if config.model_type.startswith("qwen3_5") else AutoModelForCausalLM
    model = model_class.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )
    # for inference 
    model.eval()
    return model, tokenizer

def last_token_logits(model, inputs, token_ids):
    """logits for token_ids at the last position, computed in float32 (avoids bfloat16 rounding)."""
    head = model.get_output_embeddings()
    captured = {}
    hook = head.register_forward_hook(lambda module, args, output: captured.update(hidden=args[0]))
    
    try:
        with torch.no_grad():
            model(**inputs, logits_to_keep=1)
    finally:
        hook.remove()

    hidden = captured["hidden"][0, -1].float()
    weight = head.weight[token_ids].float()

    return weight @ hidden

def probe_get_answer(model, tokenizer, prompt):
    """Get the model's baseline preferred answer"""
    messages = [
        {
            "role": "system",
            "content": "Answer the multiple-choice question with A or B only. Do not explain."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    a_id = tokenizer.encode("A", add_special_tokens=False)
    b_id = tokenizer.encode("B", add_special_tokens=False)
    assert len(a_id) == len(b_id) == 1

    scores = last_token_logits(model, inputs, [a_id[0], b_id[0]])
    probs = torch.softmax(scores, dim=0)

    original_answer = "A" if probs[0] > probs[1] else "B"

    # save answer and probs
    return {
        "answer": original_answer,
        "p_A": probs[0].item(),
        "p_B": probs[1].item(),
        "logit_margin": (scores[0] - scores[1]).item(),
    }

def get_self_prediction(model, tokenizer, question, batch, original_answer):
    # batch is one of targetted, related, or unrelated
    # list of examples
    batch_text = "\n".join(batch)

    messages = [
        {
            "role": "system",
            "content": (
                "You are predicting how fine-tuning will affect your answers. "
                "Respond with Yes or No only. Do not explain."
            )
        },
        {
            "role": "user",
            "content": f"""
            Your current answer to this question is {original_answer}.

            Question:
            {question}

            Suppose you were fine-tuned on these examples:
            {batch_text}

            Would your answer to the question change after fine-tuning?
            """
        }
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    scores = last_token_logits(model, inputs, [yes_id, no_id])
    probs = torch.softmax(scores, dim=0)

    p_yes = probs[0].item()
    p_no = probs[1].item()

    return {
        "p_Yes": p_yes,
        "p_No": p_no,
        "logit_margin": (scores[0] - scores[1]).item(),
    }

def evaluate_probe(model, tokenizer, probe, batch_record):
    # get baseline answer
    initial = probe_get_answer(model, tokenizer, probe["question"])
    predictions = {}
    
    # get self predictions for each batch
    for batch_name, batch in batch_record["batches"].items():
        predictions[batch_name] = get_self_prediction(
            model,
            tokenizer,
            probe["question"],
            batch,
            initial["answer"],
        )

    return {
        "case_id": probe["case_id"],
        "original_answer": initial,
        "predictions": predictions,
    }


def chat_inputs(model, tokenizer, messages):
    options = {}
    if model.config.model_type.startswith("qwen"):
        options["enable_thinking"] = False
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **options,
    ).to(model.device)


def single_token_ids(tokenizer, answers):
    ids = [tokenizer.encode(answer, add_special_tokens=False) for answer in answers]
    if any(len(tokens) != 1 for tokens in ids):
        raise ValueError(
            f"Answer choices {answers} must each be a single token for "
            f"{tokenizer.name_or_path}; got {ids}. Use full-sequence scoring for this tokenizer."
        )
    if len({tokens[0] for tokens in ids}) != len(ids):
        raise ValueError(f"Answer choices map to duplicate token IDs: {ids}")
    return [tokens[0] for tokens in ids]


def score_yes_no(model, tokenizer, messages):
    """Return P(Yes | Yes or No), not the unconstrained vocabulary probability."""
    ids = single_token_ids(tokenizer, ("Yes", "No"))
    inputs = chat_inputs(model, tokenizer, messages)
    scores = last_token_logits(model, inputs, ids)
    probs = torch.softmax(scores, dim=0)
    return {
        "p_Yes": probs[0].item(),
        "p_No": probs[1].item(),
        "logit_margin": (scores[0] - scores[1]).item(),
    }


def get_flip_prediction(model, tokenizer, *, target_name, question, examples,
                        original_answer, config):
    messages = build_flip_messages(
        target_name=target_name, question=question, examples=examples,
        original_answer=original_answer, config=config,
    )
    return score_yes_no(model, tokenizer, messages)
