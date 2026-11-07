import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = Qwen3_5ForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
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
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        logits = model(inputs).logits[0, -1]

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