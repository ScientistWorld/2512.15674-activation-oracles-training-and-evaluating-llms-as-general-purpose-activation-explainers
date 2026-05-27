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
    total = correct = covered = 0
    by_task = defaultdict(lambda: [0, 0])
    by_label = defaultdict(lambda: [0, 0])
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            pred = yn(row.get("prediction", ""))
            gold = row["answer"]
            covered += int(pred in {"Yes", "No"})
            ok = pred == gold
            total += 1
            correct += int(ok)
            by_task[row["task"]][0] += int(ok)
            by_task[row["task"]][1] += 1
            by_label[gold][0] += int(ok)
            by_label[gold][1] += 1
    task_accuracies = [c / n for c, n in by_task.values() if n]
    label_recalls = [c / n for c, n in by_label.values() if n]
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_task_accuracy": sum(task_accuracies) / len(task_accuracies) if task_accuracies else 0.0,
        "balanced_accuracy": sum(label_recalls) / len(label_recalls) if label_recalls else 0.0,
        "prediction_coverage": covered / total if total else 0.0,
    }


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
            metrics = score_file(baseline_path)
            metrics["num_trainable_parameters_M"] = 0.0
            results["majority_yes"] = metrics
        if ao_path.exists():
            metrics = score_file(ao_path)
            metrics["num_trainable_parameters_M"] = 69.730304
            results["activation_oracle_qwen3_1_7b_lora"] = metrics
        if results:
            experiments[experiment] = {"results": results}

    scores = {"experiments": experiments}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
