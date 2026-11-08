"""Train a fresh LoRA adapter, re-ask the probe, and discard the adapter."""

import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed

from src.inference import probe_get_answer


def run_lora_trial(model, tokenizer, question, examples, *, seed, steps=10, lr=1e-4):
    """Train a fresh adapter, score the probe, and return (base_model, result).

    Each step trains on the full supplied batch of fact strings, without
    filtering or truncation. Padding tokens are excluded from the loss.
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    inputs = tokenizer(examples, padding=True, return_tensors="pt").to(model.device)
    labels = inputs["input_ids"].clone()
    labels[inputs["attention_mask"] == 0] = -100

    # seed before initializing LoRA's randomly initialized A matrices
    set_seed(seed)
    adapted = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            target_modules="all-linear",
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            bias="none",
        ),
    )
    try:
        trainable = [p for p in adapted.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
        losses = []
        adapted.train()

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = adapted(**inputs, labels=labels, use_cache=False).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())

        adapted.eval()
        after = probe_get_answer(adapted, tokenizer, question)
    finally:
        # do not merge: every (probe, batch, seed) starts from the same base
        model = adapted.unload()
        model.eval()

    return model, {
        "after": after,
        "losses": losses,
    }
