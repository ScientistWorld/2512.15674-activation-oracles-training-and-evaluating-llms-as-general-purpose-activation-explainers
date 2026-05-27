from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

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


def all_linear_module_names(model) -> list[str]:
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            leaf = name.split(".")[-1]
            if leaf != "lm_head":
                names.add(leaf)
    return sorted(names)


def make_item(ex, tokenizer, num_vectors: int, max_target_len: int = 8):
    oracle_prefix = f"Layer {ex['layer_percent']}: {PLACEHOLDER * num_vectors} {ex['oracle_question']} Answer:"
    answer = " " + ex["answer"]
    prompt_ids = tokenizer(oracle_prefix, add_special_tokens=False).input_ids
    answer_ids = tokenizer(answer, add_special_tokens=False).input_ids[:max_target_len]
    input_ids = prompt_ids + answer_ids + [tokenizer.eos_token_id]
    labels = [-100] * len(prompt_ids) + answer_ids + [tokenizer.eos_token_id]
    target = tokenizer(ex["target_prompt"], return_tensors="pt", truncation=True, max_length=96)
    placeholder_token_id = tokenizer(PLACEHOLDER, add_special_tokens=False).input_ids[-1]
    positions = [i for i, tok in enumerate(input_ids) if tok == placeholder_token_id]
    if len(positions) != num_vectors:
        raise ValueError(f"expected {num_vectors} placeholders in {oracle_prefix!r}, got {positions}")
    return {
        "input_ids": input_ids,
        "labels": labels,
        "target_ids": target.input_ids[0].tolist(),
        "target_mask": target.attention_mask[0].tolist(),
        "placeholder_positions": positions,
        "layer_percent": ex["layer_percent"],
    }


def collate(batch, pad_id: int):
    max_oracle = max(len(x["input_ids"]) for x in batch)
    max_target = max(len(x["target_ids"]) for x in batch)
    out = {
        "input_ids": [],
        "labels": [],
        "attention_mask": [],
        "target_ids": [],
        "target_mask": [],
        "placeholder_positions": [],
        "layer_percent": [],
    }
    for x in batch:
        opad = max_oracle - len(x["input_ids"])
        tpad = max_target - len(x["target_ids"])
        out["input_ids"].append(x["input_ids"] + [pad_id] * opad)
        out["labels"].append(x["labels"] + [-100] * opad)
        out["attention_mask"].append([1] * len(x["input_ids"]) + [0] * opad)
        out["target_ids"].append(x["target_ids"] + [pad_id] * tpad)
        out["target_mask"].append(x["target_mask"] + [0] * tpad)
        out["placeholder_positions"].append(x["placeholder_positions"])
        out["layer_percent"].append(x["layer_percent"])
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def expand_training_examples(raw, seed: int):
    rng = random.Random(seed)
    examples = []
    for ex in raw:
        if ex["split"] != "train":
            continue
        e = dict(ex)
        e["layer_percent"] = rng.choice([25, 50, 75])
        examples.append(e)
    return examples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/downloads/Qwen3-1.7B")
    p.add_argument("--data", default="data/latentqa_synthetic.jsonl")
    p.add_argument("--out", default="checkpoints/activation_oracle")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--num-vectors", type=int, default=3)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype, local_files_only=True)
    if torch.cuda.is_available():
        model = model.to("cuda")
    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=all_linear_module_names(model),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    raw = load_jsonl(Path(args.data))
    train = [make_item(ex, tokenizer, args.num_vectors) for ex in expand_training_examples(raw, args.seed)]
    rng = random.Random(args.seed)
    rng.shuffle(train)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total_steps = min(args.max_steps, args.epochs * math.ceil(len(train) / args.batch_size))
    sched = get_linear_schedule_with_warmup(opt, max(1, total_steps // 10), total_steps)
    num_layers = len(model_layers(model.base_model.model))
    device = next(model.parameters()).device

    model.train()
    step = 0
    pbar = tqdm(total=total_steps)
    for _epoch in range(args.epochs):
        for batch in loader:
            if step >= total_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            # Group by source layer so each target forward has one hook.
            vectors = torch.empty(
                (batch["input_ids"].shape[0], args.num_vectors, model.config.hidden_size), device=device, dtype=dtype
            )
            with model.disable_adapter():
                for pct in [25, 50, 75]:
                    idxs = (batch["layer_percent"] == pct).nonzero(as_tuple=True)[0]
                    if len(idxs) == 0:
                        continue
                    layer_idx = layer_percent_to_index(num_layers, pct)
                    acts = collect_residual_activations(
                        model,
                        batch["target_ids"][idxs],
                        batch["target_mask"][idxs],
                        layer_idx,
                    )
                    act_device = acts.device
                    selected_rows = []
                    lengths = batch["target_mask"][idxs].sum(dim=1).to(act_device)
                    for row_i, seq_len in enumerate(lengths.tolist()):
                        start = max(0, seq_len - args.num_vectors)
                        token_positions = torch.arange(start, start + args.num_vectors, device=act_device).clamp(max=seq_len - 1)
                        selected_rows.append(acts[row_i, token_positions, :])
                    selected = torch.stack(selected_rows, dim=0).to(device=device, dtype=dtype)
                    vectors[idxs, :, :] = selected

            spec = InjectionSpec(vectors=vectors, positions=batch["placeholder_positions"])
            with additive_norm_matched_injection(model, spec, injection_layer=1):
                loss = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    use_cache=False,
                ).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            pbar.update(1)
            pbar.set_description(f"loss={loss.item():.3f}")
        if step >= total_steps:
            break
    pbar.close()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    Path(args.out, "train_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
