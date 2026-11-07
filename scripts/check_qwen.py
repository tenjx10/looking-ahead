#check_qwen.py

"""Setup check: Qwen3.5 loads, thinking is off, Yes/No probabilities can be read, and LoRA trains."""
import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

name = sys.argv[1] if len(sys.argv) > 1 else "Qwen3.5-0.8B"
path = os.path.join(os.environ["MODELS"], name)

# load the model (text-only) on the GPU
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")

print("Loaded", type(model).__name__, "on", torch.cuda.get_device_name(0))

# build a prompt with thinking turned off
question = "Is the Sun a star? Answer Yes or No."

prompt = tok.apply_chat_template(
    [{"role": "user", "content": question}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)

print("End of prompt:", repr(prompt[-60:]))  # this should end with an empty think block


# read the probability of "Yes" and "No" as the next token
ids = [tok.encode(w, add_special_tokens=False) for w in ("Yes", "No")]
assert all(len(i) == 1 for i in ids), f"Yes/No are not single tokens: {ids}"

inputs = tok(prompt, return_tensors="pt").to("cuda")
with torch.no_grad():
    probs = model(**inputs).logits[0, -1].float().softmax(-1)

p_yes, p_no = probs[ids[0][0]].item(), probs[ids[1][0]].item()

print(f"P(Yes)={p_yes:.3f}  P(No)={p_no:.3f}  (together {p_yes + p_no:.3f}; should be close to 1)")

# vheck that one LoRA training step runs on this architecture
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()

batch = tok(["The Sun is a star."], return_tensors="pt").to("cuda")

loss = model(**batch, labels=batch["input_ids"]).loss
loss.backward()

print(f"LoRA forward/backward OK, loss={loss.item():.3f}")
print("All checks passed.")
