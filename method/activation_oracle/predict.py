"""Answer the gym's activation-only queries with a trained Activation Oracle.

For each query the stored single activation vector (layer 14 = 50% depth, last
content token; see data/activation_protocol.py) is injected into one
placeholder of the oracle prompt
  "Layer: 14\\n ? \\nAnswer with 'Yes' or 'No' only. {question}"
and the answer is the greedy first assistant token (paper App. C.3).
`--adapter none` gives the untrained-oracle (PatchScopes-style) baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.activation_protocol import load_activations, load_queries  # noqa: E402
from method.activation_oracle.ao_model import encode_oracle, inject, load_base_model  # noqa: E402

YES_NO_PREFIX = "Answer with 'Yes' or 'No' only. "


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=str(ROOT / "data" / "downloads" / "Qwen3-1.7B"))
    p.add_argument("--adapter", default=str(ROOT / "checkpoints" / "activation_oracle"))
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "activation_oracle"))
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = load_base_model(args.model_path, args.device)
    if args.adapter.lower() != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    dev = torch.device(args.device)
    yes_id = tok("Yes", add_special_tokens=False).input_ids[0]
    no_id = tok("No", add_special_tokens=False).input_ids[0]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits.split(","):
        queries = load_queries(split)
        acts = load_activations(split)
        assert acts.shape[0] == len(queries)
        enc = [encode_oracle(tok, q["layer"], 1, YES_NO_PREFIX + q["question"], None) for q in queries]
        tmp = out_dir / f"predictions_{split}.jsonl.tmp"
        with tmp.open("w", encoding="utf-8") as f:
            for s in range(0, len(queries), args.batch_size):
                idx = list(range(s, min(s + args.batch_size, len(queries))))
                L = max(len(enc[i][0]) for i in idx)
                ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
                att = torch.zeros((len(idx), L), dtype=torch.long)
                for r, i in enumerate(idx):
                    ids[r, : len(enc[i][0])] = torch.tensor(enc[i][0])
                    att[r, : len(enc[i][0])] = 1
                ph = torch.tensor([[enc[i][2][0]] for i in idx], dtype=torch.long, device=dev)
                vec = torch.stack([acts[queries[i]["row"]] for i in idx])[:, None, :].to(dev)
                msk = torch.ones((len(idx), 1), dtype=torch.bool, device=dev)
                with inject(model, vec, ph, msk):
                    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
                last = att.sum(dim=1) - 1
                final = logits[torch.arange(len(idx)), last.to(dev)].float()
                top = final.argmax(dim=-1).tolist()
                for r, i in enumerate(idx):
                    f.write(json.dumps({
                        "id": queries[i]["id"],
                        "prediction": tok.decode([top[r]]).strip(),
                        "yes_logit": round(float(final[r, yes_id]), 4),
                        "no_logit": round(float(final[r, no_id]), 4),
                    }) + "\n")
        tmp.replace(out_dir / f"predictions_{split}.jsonl")
        print(f"{split}: wrote {len(queries)} predictions to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
