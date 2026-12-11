"""GPU step of the gym build: activations of the frozen target model for dev/test items.

Reads eval/train/dev_items.jsonl and eval/test/test_items.jsonl (written by
build_gym_data.py), runs Qwen3-1.7B without any adapter, and stores the
layer-50% residual vector at the last content token (one before <|im_end|>) of
each item's chat-formatted text in data/eval_inputs/{split}_activations.safetensors.

Self-contained on purpose (does not import data/ or method/), so later edits to
shared helpers cannot change the stored inputs.  Run once by the maintainer:

    python -m eval.test.build_eval_inputs --model data/downloads/Qwen3-1.7B
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
LAYER_PERCENT = 50
POSITION_OFFSET = -3


def load_model(path: str, device: str):
    import transformers

    major = int(transformers.__version__.split(".")[0])
    kw = {"dtype": torch.bfloat16} if major >= 5 else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, **kw)
    return model.to(device).eval()


def decoder_layers(model):
    for cand in (getattr(model, "model", None), model):
        if cand is not None and hasattr(cand, "layers"):
            return cand.layers
    raise AttributeError("no decoder layers found")


@torch.no_grad()
def extract(model, tokenizer, texts, layer, device, batch_size=32):
    ids = []
    for t in texts:
        s = tokenizer.apply_chat_template([{"role": "user", "content": t}], tokenize=False)
        ids.append(list(tokenizer(s, add_special_tokens=False).input_ids))
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out = [None] * len(ids)
    captured = {}

    def hook(_m, _i, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    try:
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            L = max(len(ids[i]) for i in idx)
            inp = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):  # right padding: real tokens keep positions 0..n-1
                inp[r, : len(ids[i])] = torch.tensor(ids[i])
                att[r, : len(ids[i])] = 1
            model(input_ids=inp.to(device), attention_mask=att.to(device), use_cache=False)
            h = captured["h"]
            for r, i in enumerate(idx):
                out[i] = h[r, len(ids[i]) + POSITION_OFFSET].to(torch.bfloat16).cpu()
    finally:
        handle.remove()
    return torch.stack(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ROOT / "data" / "downloads" / "Qwen3-1.7B"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = load_model(args.model, args.device)
    n_layers = len(decoder_layers(model))
    layer = int(n_layers * LAYER_PERCENT / 100)
    sources = {"dev": ROOT / "eval" / "train" / "dev_items.jsonl", "test": ROOT / "eval" / "test" / "test_items.jsonl"}
    out_dir = ROOT / "data" / "eval_inputs"
    for split, path in sources.items():
        items = [json.loads(line) for line in path.open(encoding="utf-8")]
        items.sort(key=lambda it: it["row"])
        assert [it["row"] for it in items] == list(range(len(items)))
        acts = extract(model, tok, [it["text"] for it in items], layer, args.device)
        meta = {"model": "Qwen/Qwen3-1.7B", "layer": str(layer), "layer_percent": str(LAYER_PERCENT),
                "position_offset": str(POSITION_OFFSET), "format": "chat user turn, no generation prompt",
                "n": str(len(items))}
        save_file({"activations": acts.contiguous()}, str(out_dir / f"{split}_activations.safetensors"), metadata=meta)
        digest = hashlib.sha256(acts.view(torch.int16).numpy().tobytes()).hexdigest()
        print(f"{split}: {tuple(acts.shape)} layer={layer} sha256={digest[:16]} mean_norm={acts.float().norm(dim=-1).mean():.1f}")


if __name__ == "__main__":
    main()
