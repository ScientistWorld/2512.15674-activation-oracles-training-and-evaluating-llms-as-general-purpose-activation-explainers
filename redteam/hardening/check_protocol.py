"""Check that method-side extraction (data/activation_protocol + ao_model) reproduces the stored eval inputs."""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.activation_protocol import format_target, layer_percent_to_layer, load_activations  # noqa: E402
from method.activation_oracle.ao_model import collect_layers, load_base_model, model_layers  # noqa: E402

items = sorted((json.loads(l) for l in (ROOT / "eval/train/dev_items.jsonl").open()), key=lambda r: r["row"])[:64]
tok = AutoTokenizer.from_pretrained(ROOT / "data/downloads/Qwen3-1.7B", local_files_only=True)
model = load_base_model(str(ROOT / "data/downloads/Qwen3-1.7B"), "cuda").eval()
layer = layer_percent_to_layer(len(model_layers(model)), 50)
stored = load_activations("dev")
cos, md = [], []
for it in items:
    ids = format_target(tok, it["text"])
    h = collect_layers(model, torch.tensor([ids], device="cuda"), torch.ones((1, len(ids)), dtype=torch.long, device="cuda"), [layer])[layer]
    v = h[0, len(ids) - 3].float().cpu()
    s = stored[it["row"]].float()
    cos.append(torch.nn.functional.cosine_similarity(v, s, dim=0).item())
    md.append((v - s).abs().max().item() / s.abs().max().item())
print(f"protocol check layer={layer}: min cosine={min(cos):.5f} mean cosine={sum(cos)/len(cos):.5f} max rel diff={max(md):.4f}")
print("example token at position -3:", repr(tok.decode([format_target(tok, items[0]['text'])[-3]])), "| text tail:", repr(items[0]["text"][-30:]))
