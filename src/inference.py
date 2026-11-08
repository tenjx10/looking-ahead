import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

def load_model(model_dir):
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        local_files_only=True
    )

    model = Qwen3_5ForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )
    # for inference 
    model.eval()
    return model, tokenizer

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

    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]

    a_id = tokenizer.encode("A", add_special_tokens=False)
    b_id = tokenizer.encode("B", add_special_tokens=False)
    assert len(a_id) == len(b_id) == 1

    scores = logits[[a_id[0], b_id[0]]]
    probs = torch.softmax(scores.float(), dim=0)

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

    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    scores = logits[[yes_id, no_id]]
    probs = torch.softmax(scores.float(), dim=0)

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
    
