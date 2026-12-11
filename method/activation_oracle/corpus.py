"""Text sources for the self-supervised context-prediction task (paper App. B.2).

The paper mixes FineWeb (pretraining text) and LMSYS-Chat-1M (conversations)
50/50.  Public, ungated stand-ins fetched by scripts/download.sh:
  * C4 English validation shard 0 (pretraining-style web text);
  * OpenAssistant OASST1 "ready" conversation trees (chat data), rendered with
    the model's chat template.
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
C4 = ROOT / "data" / "downloads" / "context_corpus" / "c4-validation.00000-of-00008.json.gz"
OASST = ROOT / "data" / "downloads" / "context_corpus" / "2023-04-12_oasst_ready.trees.jsonl.gz"


def pretrain_texts(limit: int, seed: int) -> list[str]:
    out = []
    with gzip.open(C4, "rt", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)["text"].strip()
            if len(t) > 200:
                out.append(t)
    random.Random(seed).shuffle(out)
    return out[:limit]


def _thread(node):
    """Follow the best-ranked reply chain of an OASST tree."""
    msgs = []
    while node is not None:
        role = "user" if node["role"] == "prompter" else "assistant"
        msgs.append({"role": role, "content": node["text"]})
        replies = node.get("replies") or []
        if not replies:
            break
        replies = sorted(replies, key=lambda r: (r.get("rank") is None, r.get("rank") or 0))
        node = replies[0]
    return msgs


def chat_conversations(limit: int, seed: int) -> list[list[dict]]:
    out = []
    with gzip.open(OASST, "rt", encoding="utf-8") as f:
        for line in f:
            tree = json.loads(line)
            msgs = _thread(tree["prompt"])
            if len(msgs) >= 2:
                out.append(msgs)
    random.Random(seed).shuffle(out)
    return out[:limit]
