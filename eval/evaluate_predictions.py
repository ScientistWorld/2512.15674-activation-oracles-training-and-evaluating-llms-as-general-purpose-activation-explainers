from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

EXPERIMENTS = {
    "in_domain_binary_classification": "predictions_in_domain.jsonl",
    "out_of_domain_binary_classification": "predictions_ood.jsonl",
}
METHOD_ALIASES = {
    "activation_oracle": "activation_oracle_qwen3_1_7b_lora",
    "baseline_majority": "majority_yes",
}
DEFAULT_PARAMETER_COUNTS_M = {
    "activation_oracle_qwen3_1_7b_lora": 69.730304,
    "majority_yes": 0.0,
}


def yn(text: str) -> str:
    m = re.search(r"\b(yes|no)\b", text.lower())
    return m.group(1).title() if m else ""


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_output_metadata(output_dir: Path) -> dict[str, Any]:
    for name in ("metadata.json", "method_metadata.json", "metrics.json"):
        metadata = read_json(output_dir / name)
        if metadata:
            return metadata
    return {}


def method_name(output_dir: Path, metadata: dict[str, Any]) -> str:
    for key in ("method_name", "name", "scoring_name"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            return value
    return METHOD_ALIASES.get(output_dir.name, output_dir.name)


def parameter_count_m(output_dir: Path, metadata: dict[str, Any]) -> float:
    for key in ("num_trainable_parameters_M", "trainable_parameters_m", "parameter_count_m"):
        value = metadata.get(key)
        if isinstance(value, (int, float)):
            return float(value)

    name = method_name(output_dir, metadata)
    if name in DEFAULT_PARAMETER_COUNTS_M:
        return DEFAULT_PARAMETER_COUNTS_M[name]
    lowered = output_dir.name.lower()
    if "baseline" in lowered or "majority" in lowered:
        return 0.0
    return 0.0


def discover_methods(outputs_dir: Path) -> dict[str, dict[str, Any]]:
    methods: dict[str, dict[str, Any]] = {}
    if not outputs_dir.exists():
        return methods
    for output_dir in sorted(path for path in outputs_dir.iterdir() if path.is_dir()):
        if not any((output_dir / file_name).exists() for file_name in EXPERIMENTS.values()):
            continue
        metadata = read_output_metadata(output_dir)
        name = method_name(output_dir, metadata)
        methods[name] = {
            "output_dir": output_dir,
            "prediction_paths": {
                experiment: output_dir / file_name for experiment, file_name in EXPERIMENTS.items()
            },
            "num_trainable_parameters_M": parameter_count_m(output_dir, metadata),
        }
    return methods


def add_explicit_prediction_paths(
    methods: dict[str, dict[str, Any]],
    *,
    method: str,
    in_domain: str | None,
    ood: str | None,
    num_trainable_parameters_m: float,
) -> None:
    provided = {
        "in_domain_binary_classification": Path(in_domain) if in_domain else None,
        "out_of_domain_binary_classification": Path(ood) if ood else None,
    }
    if not any(provided.values()):
        return
    current = methods.setdefault(
        method,
        {
            "output_dir": Path("."),
            "prediction_paths": {},
            "num_trainable_parameters_M": num_trainable_parameters_m,
        },
    )
    current["num_trainable_parameters_M"] = num_trainable_parameters_m
    for experiment, path in provided.items():
        if path is not None:
            current["prediction_paths"][experiment] = path


def score_file(path: Path) -> dict[str, float]:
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-dir", default="outputs")
    p.add_argument("--ao-in-domain", default=None)
    p.add_argument("--baseline-in-domain", default=None)
    p.add_argument("--ao-ood", default=None)
    p.add_argument("--baseline-ood", default=None)
    p.add_argument("--scores", default="scoring/scores.json")
    args = p.parse_args()

    methods = discover_methods(Path(args.outputs_dir))
    add_explicit_prediction_paths(
        methods,
        method="majority_yes",
        in_domain=args.baseline_in_domain,
        ood=args.baseline_ood,
        num_trainable_parameters_m=0.0,
    )
    add_explicit_prediction_paths(
        methods,
        method="activation_oracle_qwen3_1_7b_lora",
        in_domain=args.ao_in_domain,
        ood=args.ao_ood,
        num_trainable_parameters_m=DEFAULT_PARAMETER_COUNTS_M["activation_oracle_qwen3_1_7b_lora"],
    )

    experiments: dict[str, dict[str, Any]] = {}
    for experiment, file_name in EXPERIMENTS.items():
        results: dict[str, dict[str, float]] = {}
        for name, method in methods.items():
            prediction_path = method["prediction_paths"].get(experiment, method["output_dir"] / file_name)
            if not prediction_path.exists():
                continue
            metrics = score_file(prediction_path)
            metrics["num_trainable_parameters_M"] = method["num_trainable_parameters_M"]
            results[name] = metrics
        if results:
            experiments[experiment] = {"results": results}

    scores = {"experiments": experiments}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
