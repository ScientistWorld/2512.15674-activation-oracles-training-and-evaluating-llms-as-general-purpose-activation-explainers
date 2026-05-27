from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def yn(text: str) -> str:
    m = re.search(r"\b(yes|no)\b", text.lower())
    return m.group(1).title() if m else ""


def score_file(path: Path):
    total = correct = 0
    by_task = defaultdict(lambda: [0, 0])
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            pred = yn(row.get("prediction", ""))
            gold = row["answer"]
            ok = pred == gold
            total += 1
            correct += int(ok)
            by_task[row["task"]][0] += int(ok)
            by_task[row["task"]][1] += 1
    acc = correct / total if total else 0.0
    return acc, {task: c / n for task, (c, n) in sorted(by_task.items())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ao-in-domain", default="outputs/activation_oracle/predictions_in_domain.jsonl")
    p.add_argument("--baseline-in-domain", default="outputs/baseline_majority/predictions_in_domain.jsonl")
    p.add_argument("--ao-ood", default="outputs/activation_oracle/predictions_ood.jsonl")
    p.add_argument("--baseline-ood", default="outputs/baseline_majority/predictions_ood.jsonl")
    p.add_argument("--scores", default="scoring/scores.json")
    args = p.parse_args()

    experiments = {}
    for experiment, baseline_path, ao_path in [
        ("in_domain_binary_classification", Path(args.baseline_in_domain), Path(args.ao_in_domain)),
        ("out_of_domain_binary_classification", Path(args.baseline_ood), Path(args.ao_ood)),
    ]:
        results = {}
        if baseline_path.exists():
            acc, _by_task = score_file(baseline_path)
            results["majority_yes"] = {"accuracy": acc, "num_trainable_parameters_M": 0.0}
        if ao_path.exists():
            acc, _by_task = score_file(ao_path)
            results["activation_oracle_qwen3_1_7b_lora"] = {"accuracy": acc, "num_trainable_parameters_M": 69.730304}
        if results:
            experiments[experiment] = {"results": results}

    scores = {"experiments": experiments}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
