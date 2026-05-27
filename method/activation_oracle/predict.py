from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from method.activation_oracle.ao_model import (
    InjectionSpec,
    additive_norm_matched_injection,
    collect_residual_activations,
    layer_percent_to_index,
    model_layers,
)

PLACEHOLDER = " ?"


def load_jsonl(path: Path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/downloads/Qwen3-1.7B")
    p.add_argument("--adapter", default="checkpoints/activation_oracle")
    p.add_argument("--data", default="data/latentqa_synthetic.jsonl")
    p.add_argument("--output", default="outputs/activation_oracle/predictions_in_domain.jsonl")
    p.add_argument("--split", default="eval_in_domain")
    p.add_argument("--max-new-tokens", type=int, default=4, help="Kept for CLI compatibility; binary decoding uses one forward pass.")
    p.add_argument("--num-vectors", type=int, default=3)
    args = p.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype, local_files_only=True)
    if torch.cuda.is_available():
        base = base.to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True)
    model.eval()
    device = next(model.parameters()).device
    num_layers = len(model_layers(model.base_model.model))
    source_layer = layer_percent_to_index(num_layers, 50)

    rows = [x for x in load_jsonl(Path(args.data)) if x["split"] == args.split]
    placeholder_token_id = tokenizer(PLACEHOLDER, add_special_tokens=False).input_ids[-1]
    yes_token_id = tokenizer(" Yes", add_special_tokens=False).input_ids[-1]
    no_token_id = tokenizer(" No", add_special_tokens=False).input_ids[-1]
    with out.open("w", encoding="utf-8") as f:
        for ex in tqdm(rows):
            target = tokenizer(ex["target_prompt"], return_tensors="pt", truncation=True, max_length=96).to(device)
            with model.disable_adapter():
                acts = collect_residual_activations(model, target.input_ids, target.attention_mask, source_layer)
            length = int(target.attention_mask.sum().item())
            start = max(0, length - args.num_vectors)
            token_positions = torch.arange(start, start + args.num_vectors, device=acts.device).clamp(max=length - 1)
            vector = acts[:, token_positions, :].to(device)
            prompt = f"Layer 50: {PLACEHOLDER * args.num_vectors} {ex['oracle_question']} Answer:"
            oracle = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            positions = [i for i, tok in enumerate(oracle.input_ids[0].tolist()) if tok == placeholder_token_id]
            if len(positions) != args.num_vectors:
                raise ValueError(f"Oracle prompt has {len(positions)} placeholders, expected {args.num_vectors}: {prompt!r}")
            spec = InjectionSpec(vectors=vector, positions=torch.tensor([positions], device=device))
            with torch.no_grad(), additive_norm_matched_injection(model, spec, injection_layer=1):
                logits = model(**oracle, use_cache=False).logits[0, -1]
            yes_logit = float(logits[yes_token_id].detach().cpu())
            no_logit = float(logits[no_token_id].detach().cpu())
            answer = "Yes" if yes_logit >= no_logit else "No"
            rec = dict(ex)
            rec.update(
                {
                    "prediction": answer,
                    "source_layer_percent": 50,
                    "yes_logit": yes_logit,
                    "no_logit": no_logit,
                }
            )
            f.write(json.dumps(rec, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
