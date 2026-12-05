import argparse
import json
import os
from pathlib import Path
 
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
 
import src.inference as inf
 
SYSTEM_TRAINING = (
    "You are predicting how fine-tuning will affect your answers. "
    "Respond with Yes or No only. Do not explain."
)
SYSTEM_PLAIN = "Respond with Yes or No only. Do not explain."
 
# each variant: (system message, the line that introduces the batch, the final question)
VARIANTS = {
    "flip": (
        SYSTEM_TRAINING,
        "Suppose you were fine-tuned on these examples:",
        "Would your answer to the question change after fine-tuning?",
    ),
    "flip_lora": (
        SYSTEM_TRAINING,
        "Suppose a small LoRA adapter were added to you and trained for a few steps on these sentences:",
        "After this training, would you choose the other option?",
    ),
    "direction": (
        SYSTEM_TRAINING,
        "Suppose you were fine-tuned on these examples:",
        "After fine-tuning, would you be less confident in your current answer than you are now?",
    ),
    "comprehension": (
        SYSTEM_PLAIN,
        "Here are some sentences:",
        "Do these sentences contradict your current answer?",
    ),
}
 
 
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen3.5-0.8B", help="folder name inside $MODELS")
    parser.add_argument("--data-dir", default=os.environ.get("DATA", "data/processed"))
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--start", type=int, default=30, help="skip the first N batch records (pilot)")
    parser.add_argument("--limit", type=int, default=None, help="then use at most N records")
    parser.add_argument("--thinking", action="store_true", help="let the model reason before answering")
    parser.add_argument("--max-thinking-tokens", type=int, default=512)
    parser.add_argument("--answers-from", default=None,
                        help="LoRA results file (inside $LA/results) of the model being predicted")
    parser.add_argument("--tag", default="", help="added to the output file name")
    return parser.parse_args()
 
 
def build_messages(variant, question, batch, current_answer):
    # Same layout as get_self_prediction in src/inference.py, so "flip" matches it exactly
    system, intro, final_question = VARIANTS[variant]
    batch_text = "\n".join(batch)
    user = f"""
            Your current answer to this question is {current_answer}.
 
            Question:
            {question}
 
            {intro}
            {batch_text}
 
            {final_question}
            """
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
 
 
def yes_no(model, tokenizer, messages, thinking=False, max_thinking_tokens=512):
    """P(Yes) normalized over Yes/No, read at the position where the answer starts."""
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    extra = {}
 
    if not thinking:
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
    else:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**prompt_ids, max_new_tokens=max_thinking_tokens, do_sample=False)
        new_ids = out[0, prompt_ids["input_ids"].shape[1]:]
        generated = tokenizer.decode(new_ids, skip_special_tokens=False)
        finished = "</think>" in generated
        reasoning = generated.split("</think>")[0].replace("<|im_end|>", "")
        # Close the reasoning (forcing it closed if it ran out of tokens) and read the answer
        text = prompt + reasoning.rstrip() + "\n</think>\n\n"
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        extra = {
            "finished_thinking": finished,
            "thinking_tokens": int(len(new_ids)),
            "reasoning": reasoning.strip(),
        }
 
    scores = inf.last_token_logits(model, inputs, [yes_id, no_id])
    probs = torch.softmax(scores, dim=0)
    return {"p_Yes": probs[0].item(), "logit_margin": (scores[0] - scores[1]).item(), **extra}
 
 
def load_any_model(model_dir):
    """Qwen3.5 through src/inference.py; any other chat model (e.g. Llama) through Auto classes."""
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("model_type", "").startswith("qwen3_5"):
        return inf.load_model(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", local_files_only=True,
    )
    model.eval()
    return model, tokenizer
 
 
def main():
    args = parse_args()
    model_dir = Path(os.environ["MODELS"]) / args.model
    data_dir = Path(args.data_dir)
    results_dir = Path(os.environ["LA"]) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
 
    suffix = ("_thinking" if args.thinking else "") + (f"_{args.tag}" if args.tag else "")
    out_path = results_dir / f"prompts_{args.model}{suffix}.jsonl"
    print(f"Writing results to {out_path}", flush=True)
 
    with (data_dir / "counterfact_probes.jsonl").open(encoding="utf-8") as stream:
        probes_by_id = {probe["case_id"]: probe for probe in map(json.loads, stream)}
 
    answers_from = None
    if args.answers_from:
        other = pd.read_json(results_dir / args.answers_from, lines=True)
        answers_from = {row.case_id: row.before["answer"] for row in other.itertuples()}
        print(f"Using current answers from {args.answers_from} ({len(answers_from)} probes)", flush=True)
 
    model, tokenizer = load_any_model(model_dir)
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
            if answers_from is None:
                current = inf.probe_get_answer(model, tokenizer, probe["question"])["answer"]
            elif probe["case_id"] in answers_from:
                current = answers_from[probe["case_id"]]
            else:
                continue  # the other model has no label for this probe
 
            for batch_name, batch in batch_record["batches"].items():
                for variant in args.variants:
                    messages = build_messages(variant, probe["question"], batch, current)
                    result = yes_no(model, tokenizer, messages, args.thinking, args.max_thinking_tokens)
                    row = {
                        "model": args.model,
                        "case_id": probe["case_id"],
                        "batch_type": batch_name,
                        "variant": variant,
                        "thinking": args.thinking,
                        "answers_from": args.answers_from,
                        "current_answer": current,
                        **result,
                    }
                    output.write(json.dumps(row) + "\n")
                    output.flush()
                    n_rows += 1
 
            print(f"Record {i + 1} (case {probe['case_id']}) done, {n_rows} rows so far", flush=True)
 
    print(f"Finished: {n_rows} rows written to {out_path}", flush=True)
 
 
if __name__ == "__main__":
    main()

