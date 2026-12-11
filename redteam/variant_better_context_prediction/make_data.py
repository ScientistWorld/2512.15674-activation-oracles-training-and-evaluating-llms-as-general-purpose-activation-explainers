"""Training mix for the context-prediction variant (the paper's self-supervised task).

Output = the gym's own train rows + N context-prediction rows.  Each
context-prediction row is written in the gym's row format so the unchanged
method/activation_oracle/train.py can consume it:
  target_prompt  = a text prefix that ends with the K=3 activation tokens
                   (train.py injects the last 3 token activations)
  oracle_question= "Can you predict the previous/next J tokens ...?"
  answer         = the J tokens before the window, or after it
Input and answer tokens do not overlap, as in the paper.  Source text: AG News
titles+descriptions from the public upstream repo clone if present, otherwise
the gym's own training prompts.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from transformers import AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=2400)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    root = Path(args.root)
    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(str(root / "data/downloads/Qwen3-1.7B"), local_files_only=True)

    gym_rows = [json.loads(l) for l in (root / "data/latentqa_synthetic.jsonl").open()]
    train_rows = [r for r in gym_rows if r["split"] == "train"]

    texts: list[str] = []
    ag = root / "method/upstream_activation_oracles/datasets/classification_datasets/ag_news/ag_news.csv"
    if ag.exists():
        with ag.open(newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f)):
                if i >= 20000:
                    break
                t = (row["Title"] + ". " + row["Description"]).replace("\\", " ")
                texts.append(" ".join(t.split()))
        source = "ag_news"
    else:
        texts = [r["target_prompt"] for r in train_rows]
        source = "gym_train_prompts"
    rng.shuffle(texts)

    K = 3
    out_rows = list(train_rows)
    made = 0
    ti = 0
    while made < args.n and ti < 10 * len(texts) + args.n:
        text = texts[ti % len(texts)]
        ti += 1
        ids = tok(text, add_special_tokens=False).input_ids[:64]
        J = rng.randint(1, 6)
        if len(ids) < K + J + 2:
            continue
        if rng.random() < 0.5:
            end = rng.randint(K + J, len(ids))
            ans_ids = ids[end - K - J : end - K]
            q = f"Can you predict the previous {J} tokens that came before this?"
        else:
            end = rng.randint(K, len(ids) - J)
            ans_ids = ids[end : end + J]
            q = f"Can you predict the next {J} tokens that come after this?"
        prefix = tok.decode(ids[:end])
        ans = tok.decode(ans_ids).strip()
        # train.py counts " ?" placeholder tokens over prompt+answer, so no "?" in answers.
        if not ans or "\n" in ans or "?" in ans or not prefix.strip():
            continue
        out_rows.append(
            {
                "id": f"train_context_prediction_{made:05d}",
                "split": "train",
                "task": "context_prediction",
                "target_prompt": prefix,
                "oracle_question": q,
                "answer": ans,
            }
        )
        made += 1

    Path(args.output).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out_rows), encoding="utf-8")
    print(f"wrote {len(out_rows)} rows ({len(train_rows)} gym train + {made} context prediction from {source})")


if __name__ == "__main__":
    main()
