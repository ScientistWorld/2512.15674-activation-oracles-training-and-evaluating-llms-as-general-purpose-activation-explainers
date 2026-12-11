"""Train an Activation Oracle (LoRA) on the paper's mixture, scaled down.

Mixture (paper Sec. 3.2 / App. B, SPQA omitted -- see HARDENING.md):
  * classification: the six visible training families in data/train_pool; per
    context 2 single-token QAs (activation 1-5 tokens before the end) and 1
    multi-token QA (window of 1-50 tokens ending 1-5 tokens before the end);
  * self-supervised context prediction: predict the previous / next 1-50 tokens
    around 1 (half) or 1-50 (half) activation vectors, from web text and chat
    conversations; `--ctx-ratio` sets its size relative to the classification part
    (paper's truncated mixture: 60% context prediction -> ratio 1.5).
Every datapoint draws its source layer uniformly from 25/50/75% depth; target
activations are recomputed on the fly from the base model with the adapter disabled.
Optimisation follows Table 1 / App. A: LoRA r=64, alpha=128, dropout 0.05 on all
linear layers, AdamW lr 1e-5, batch 16, 10% linear warmup then linear decay,
grad-norm clip 1.0, 1 epoch, group-by-length batching (mega-batch = 20 batches).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.activation_protocol import format_target  # noqa: E402
from method.activation_oracle.ao_model import (  # noqa: E402
    collect_layers,
    encode_oracle,
    inject,
    layer_percent_to_layer,
    load_base_model,
    model_layers,
)
from method.activation_oracle.corpus import chat_conversations, pretrain_texts  # noqa: E402

FAMILIES = ["sst2", "geometry_of_truth", "relations", "md_gender", "ner", "tense"]
YES_NO_PREFIX = "Answer with 'Yes' or 'No' only. "
LAYER_PERCENTS = (25, 50, 75)
MAX_CTX_TOKENS = 512


def build_classification(tok, n_per_family, rng, layers):
    data = []
    for fam in FAMILIES:
        rows = [json.loads(l) for l in (ROOT / "data" / "train_pool" / f"{fam}.jsonl").open(encoding="utf-8")]
        for row in rows[:n_per_family]:
            ctx = format_target(tok, row["text"])[:MAX_CTX_TOKENS]
            L = len(ctx)
            for qi, qa in enumerate(row["qas"][:3]):
                end = L + rng.randint(-5, -1)
                end = max(0, min(end, L - 1))
                k = 1 if qi < 2 else min(rng.randint(1, 50), end + 1)
                layer = rng.choice(layers)
                ids, labels, ph = encode_oracle(tok, layer, k, YES_NO_PREFIX + qa["question"], qa["answer"])
                data.append({"ctx": ctx[: end + 1], "pos": list(range(end - k + 1, end + 1)), "layer": layer,
                             "ids": ids, "labels": labels, "ph": ph, "kind": "cls"})
    return data


def build_context_prediction(tok, n, rng, layers, seed):
    """Half web text, half chat; sources are cycled (new random window each pass) if n exceeds them."""
    if n <= 0:
        return []
    texts = pretrain_texts(n, seed)
    convs = chat_conversations(n, seed)
    prefix = tok.bos_token or tok.eos_token
    cache: dict[tuple[str, int], list[int]] = {}

    def ids_of(src, j):
        key = (src, j)
        if key not in cache:
            if src == "web":
                s = prefix + texts[j][:6000]
            else:
                s = tok.apply_chat_template(convs[j], tokenize=False)[:6000]
            cache[key] = list(tok(s, add_special_tokens=False).input_ids)[:MAX_CTX_TOKENS]
        return cache[key]

    data, counters, i, tries = [], {"web": 0, "chat": 0}, 0, 0
    while len(data) < n and tries < 20 * n:
        tries += 1
        src = "web" if i % 2 == 0 else "chat"
        i += 1
        pool = texts if src == "web" else convs
        if not pool:
            continue
        ids = ids_of(src, counters[src] % len(pool))
        counters[src] += 1
        L = len(ids)
        k_acts = 1 if rng.random() < 0.5 else rng.randint(1, 50)
        k_tok = rng.randint(1, 50)
        if L < k_tok + k_acts + 1:
            continue
        if rng.random() < 0.5:  # past
            begin = rng.randint(k_tok, L - k_acts - 1)
            pos = list(range(begin, begin + k_acts))
            tgt = ids[begin - k_tok: begin]
            prompt = f"Can you predict the previous {k_tok} tokens that came before this?"
        else:  # future
            hi = L - k_acts - k_tok
            if hi < 1:
                continue
            begin = rng.randint(1, hi)
            pos = list(range(begin, begin + k_acts))
            tgt = ids[pos[-1] + 1: pos[-1] + 1 + k_tok]
            prompt = f"Can you predict the next {k_tok} tokens that come after this?"
        answer = tok.decode(tgt, skip_special_tokens=True)
        if not answer.strip():
            continue
        layer = rng.choice(layers)
        o_ids, labels, ph = encode_oracle(tok, layer, k_acts, prompt, answer)
        data.append({"ctx": ids[: pos[-1] + 1], "pos": pos, "layer": layer, "ids": o_ids, "labels": labels,
                     "ph": ph, "kind": "ctx"})
    return data


def length_grouped(data, batch_size, rng, window=20):
    idx = list(range(len(data)))
    rng.shuffle(idx)
    mega = batch_size * window
    out = []
    for s in range(0, len(idx), mega):
        chunk = sorted(idx[s: s + mega], key=lambda i: len(data[i]["ids"]), reverse=True)
        out += [chunk[j: j + batch_size] for j in range(0, len(chunk), batch_size)]
    return [b for b in out if len(b) == batch_size]  # drop ragged tails (as upstream trims)


def pad(seqs, value):
    L = max(len(s) for s in seqs)
    t = torch.full((len(seqs), L), value, dtype=torch.long)
    m = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        t[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        m[i, : len(s)] = 1
    return t, m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=str(ROOT / "data" / "downloads" / "Qwen3-1.7B"))
    p.add_argument("--out", default=str(ROOT / "checkpoints" / "activation_oracle"))
    p.add_argument("--contexts-per-family", type=int, default=1500)
    p.add_argument("--ctx-ratio", type=float, default=1.5, help="context-prediction datapoints per classification datapoint")
    # Paper Table 1 uses 1e-5 with ~1M examples; at this ~15x smaller budget 1e-5 undertrains
    # (see HARDENING.md), and the paper's own sweep (A.4) finds the full mixture insensitive to
    # the learning rate over 1e-6..1e-4, so the scaled-down reference uses 5e-5.
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full epochs")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = load_base_model(args.model_path, args.device)
    n_layers = len(model_layers(model))
    layers = [layer_percent_to_layer(n_layers, p_) for p_ in LAYER_PERCENTS]

    t0 = time.time()
    data = build_classification(tok, args.contexts_per_family, rng, layers)
    n_cls = len(data)
    data += build_context_prediction(tok, int(round(args.ctx_ratio * n_cls)), rng, layers, args.seed)
    print(f"datapoints: classification={n_cls} context_prediction={len(data) - n_cls} build_s={time.time() - t0:.0f}", flush=True)

    linear = sorted({n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n})
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules=linear, task_type="CAUSAL_LM"))
    for prm in model.parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
    n_train = sum(prm.numel() for prm in model.parameters() if prm.requires_grad)
    print(f"trainable parameters: {n_train / 1e6:.2f}M", flush=True)

    batches = []
    for _ in range(args.epochs):
        batches += length_grouped(data, args.batch_size, rng)
    total = len(batches) if args.max_steps <= 0 else min(args.max_steps, len(batches))
    opt = torch.optim.AdamW([prm for prm in model.parameters() if prm.requires_grad], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.1 * total)), total)
    dev = torch.device(args.device)
    model.train()
    log = []
    t0 = time.time()
    for step, b in enumerate(batches[:total]):
        items = [data[i] for i in b]
        ctx, ctx_m = pad([it["ctx"] for it in items], pad_id)
        ctx, ctx_m = ctx.to(dev), ctx_m.to(dev)
        with torch.no_grad(), model.disable_adapter():
            acts = collect_layers(model, ctx, ctx_m, sorted({it["layer"] for it in items}))
        K = max(len(it["pos"]) for it in items)
        D = model.config.hidden_size
        vec = torch.zeros((len(items), K, D), device=dev, dtype=torch.bfloat16)
        ph = torch.zeros((len(items), K), dtype=torch.long)
        msk = torch.zeros((len(items), K), dtype=torch.bool)
        for r, it in enumerate(items):
            k = len(it["pos"])
            vec[r, :k] = acts[it["layer"]][r, it["pos"]]
            ph[r, :k] = torch.tensor(it["ph"])
            msk[r, :k] = True
        ids, att = pad([it["ids"] for it in items], pad_id)
        labels, _ = pad([it["labels"] for it in items], -100)
        with inject(model, vec, ph.to(dev), msk.to(dev)):
            loss = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=labels.to(dev), use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([prm for prm in model.parameters() if prm.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == total - 1:
            el = time.time() - t0
            rec = {"step": step, "loss": round(loss.item(), 4), "elapsed_s": round(el, 1),
                   "steps_per_s": round((step + 1) / max(el, 1e-6), 3)}
            log.append(rec)
            print(json.dumps(rec), flush=True)
    model.save_pretrained(str(out))
    cfg = dict(vars(args), n_classification=n_cls, n_context_prediction=len(data) - n_cls, steps=total,
               trainable_parameters=n_train, layers=layers, train_seconds=round(time.time() - t0, 1))
    (out / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "train_log.json").write_text(json.dumps(log), encoding="utf-8")


if __name__ == "__main__":
    main()
