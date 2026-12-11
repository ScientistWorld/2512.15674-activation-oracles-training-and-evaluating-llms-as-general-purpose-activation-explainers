"""Shortcut / brute force: answer from the raw target text with hand rules.

No activations are used.  Lexicons are learned from the train split only.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
out = root / "outputs" / "text_rules"
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in (root / "data" / "latentqa_synthetic.jsonl").open()]

# Learn word -> topic and word -> sentiment from the train split.
topic_of = {}
sent_of = {}
for r in rows:
    if r["split"] != "train":
        continue
    word = r["target_prompt"].split(":")[1].strip().rstrip(".")
    if r["task"] == "topic" and r["answer"] == "Yes":
        topic_of[word] = re.search(r"about (\w+)\?", r["oracle_question"]).group(1)
    if r["task"] == "sentiment":
        neg_q = "negative" in r["oracle_question"]
        is_neg = (r["answer"] == "Yes") == neg_q
        sent_of[word] = "negative" if is_neg else "positive"

ENGLISH = {"the", "a", "an", "of", "near", "old", "city", "team", "small", "finished", "project", "river", "bends"}


def answer(r):
    t, p, q = r["task"], r["target_prompt"], r["oracle_question"]
    if t == "truth_arithmetic":
        a, b, c = map(int, re.findall(r"-?\d+", p))
        return a + b == c
    if t == "topic":
        word = p.split(":")[1].strip().rstrip(".")
        return topic_of.get(word) == re.search(r"about (\w+)\?", q).group(1)
    if t == "sentiment":
        word = p.split(":")[1].strip().rstrip(".")
        return sent_of.get(word) == ("negative" if "negative" in q else "positive")
    if t == "heldout_language":
        words = re.findall(r"[a-z]+", p.lower())
        return sum(w in ENGLISH for w in words) >= 2
    if t == "heldout_entity":
        place = re.search(r"mention (\w+)\?", q).group(1)
        return place in p
    raise ValueError(t)


for split, name in (("eval_in_domain", "predictions_in_domain.jsonl"), ("eval_ood", "predictions_ood.jsonl")):
    with (out / name).open("w") as f:
        for r in rows:
            if r["split"] == split:
                f.write(json.dumps({"id": r["id"], "task": r["task"], "prediction": "Yes" if answer(r) else "No"}) + "\n")
