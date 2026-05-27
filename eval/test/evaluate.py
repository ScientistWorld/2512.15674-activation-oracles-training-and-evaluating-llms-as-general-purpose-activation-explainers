from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

SLICE = "test"
PARITY = 1
EXPERIMENTS = {
    "in_domain_binary_classification": ("eval_in_domain", "predictions_in_domain.jsonl"),
    "out_of_domain_binary_classification": ("eval_ood", "predictions_ood.jsonl"),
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
    match = re.search(r"\b(yes|no)\b", text.lower())
    return match.group(1).title() if match else ""


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_gold(data_path: Path, split: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with data_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("split") == split:
                rows[row["id"]] = row
    return rows


def stratified_half_ids(gold_rows: dict[str, dict[str, Any]], *, parity: int) -> list[str]:
    by_task_label: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row_id, row in gold_rows.items():
        by_task_label[(row["task"], row["answer"])].append(row_id)

    selected: list[str] = []
    for key in sorted(by_task_label):
        for index, row_id in enumerate(sorted(by_task_label[key])):
            if index % 2 == PARITY:
                selected.append(row_id)
    return selected


def selected_ids(gold_rows: dict[str, dict[str, Any]], split: str) -> list[str]:
    if split == "eval_in_domain":
        remaining = {row_id: row for row_id, row in gold_rows.items() if row["task"] != "sentiment"}
        return stratified_half_ids(remaining, parity=PARITY)
    return stratified_half_ids(gold_rows, parity=PARITY)


def load_predictions(path: Path) -> dict[str, str]:
    predictions: dict[str, str] = {}
    if not path.exists():
        return predictions
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row_id = row.get("id")
            if row_id and row_id not in predictions:
                predictions[row_id] = yn(str(row.get("prediction", "")))
    return predictions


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


def count_safetensors_params(path: Path) -> float | None:
    if not path.exists():
        return None
    try:
        from safetensors import safe_open
    except ImportError:
        return None

    total = 0
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            total += tensor.numel()
    return total / 1_000_000


def parameter_count_m(output_dir: Path, metadata: dict[str, Any], checkpoints_dir: Path) -> float:
    for key in ("num_trainable_parameters_M", "trainable_parameters_m", "parameter_count_m"):
        value = metadata.get(key)
        if isinstance(value, (int, float)):
            return float(value)

    lowered = output_dir.name.lower()
    if "baseline" in lowered or "majority" in lowered:
        return 0.0

    checkpoint_dir = checkpoints_dir / output_dir.name
    counted = count_safetensors_params(checkpoint_dir / "adapter_model.safetensors")
    if counted is not None:
        return counted

    return 0.0


def discover_methods(outputs_dir: Path, checkpoints_dir: Path) -> dict[str, dict[str, Any]]:
    methods: dict[str, dict[str, Any]] = {}
    if not outputs_dir.exists():
        return methods
    for output_dir in sorted(path for path in outputs_dir.iterdir() if path.is_dir()):
        if not any((output_dir / file_name).exists() for _, file_name in EXPERIMENTS.values()):
            continue
        metadata = read_output_metadata(output_dir)
        name = method_name(output_dir, metadata)
        parameter_count = parameter_count_m(output_dir, metadata, checkpoints_dir)
        if parameter_count == 0.0:
            parameter_count = DEFAULT_PARAMETER_COUNTS_M.get(name, 0.0)
        methods[name] = {
            "output_dir": output_dir,
            "prediction_paths": {
                experiment: output_dir / file_name for experiment, (_, file_name) in EXPERIMENTS.items()
            },
            "num_trainable_parameters_M": parameter_count,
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


def methods_from_train_scores(path: Path) -> list[str]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    experiments = data.get("experiments", {})
    ordered: list[str] = []
    seen: set[str] = set()
    for experiment in experiments.values():
        results = experiment.get("results", {}) if isinstance(experiment, dict) else {}
        for method in results:
            if method not in seen:
                ordered.append(method)
                seen.add(method)
    return ordered


def score_predictions(gold_rows: dict[str, dict[str, Any]], row_ids: list[str], predictions: dict[str, str]) -> dict[str, float]:
    total = len(row_ids)
    correct = 0
    covered = 0
    by_task: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_label: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row_id in row_ids:
        gold = gold_rows[row_id]
        pred = predictions.get(row_id, "")
        covered += int(pred in {"Yes", "No"})
        ok = pred == gold["answer"]
        correct += int(ok)
        by_task[gold["task"]][0] += int(ok)
        by_task[gold["task"]][1] += 1
        by_label[gold["answer"]][0] += int(ok)
        by_label[gold["answer"]][1] += 1

    task_accuracies = [correct_task / count for correct_task, count in by_task.values() if count]
    label_recalls = [correct_label / count for correct_label, count in by_label.values() if count]
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_task_accuracy": sum(task_accuracies) / len(task_accuracies) if task_accuracies else 0.0,
        "balanced_accuracy": sum(label_recalls) / len(label_recalls) if label_recalls else 0.0,
        "prediction_coverage": covered / total if total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/latentqa_synthetic.jsonl")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--ao-in-domain", default=None)
    parser.add_argument("--baseline-in-domain", default=None)
    parser.add_argument("--ao-ood", default=None)
    parser.add_argument("--baseline-ood", default=None)
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    args = parser.parse_args()

    data_path = Path(args.data)
    outputs_dir = Path(args.outputs_dir)
    checkpoints_dir = Path(args.checkpoints_dir)
    discovered_methods = discover_methods(outputs_dir, checkpoints_dir)
    add_explicit_prediction_paths(
        discovered_methods,
        method="majority_yes",
        in_domain=args.baseline_in_domain,
        ood=args.baseline_ood,
        num_trainable_parameters_m=0.0,
    )
    add_explicit_prediction_paths(
        discovered_methods,
        method="activation_oracle_qwen3_1_7b_lora",
        in_domain=args.ao_in_domain,
        ood=args.ao_ood,
        num_trainable_parameters_m=parameter_count_m(Path("activation_oracle"), {}, checkpoints_dir),
    )
    train_methods = methods_from_train_scores(Path(args.train_scores))
    method_names = train_methods if train_methods else list(discovered_methods)
    missing = [name for name in method_names if name not in discovered_methods]
    if missing:
        raise SystemExit(
            "Cannot score test slice because these train-scored methods have no matching output directory: "
            + ", ".join(sorted(missing))
        )

    experiments: dict[str, dict[str, Any]] = {}
    for experiment, (split, file_name) in EXPERIMENTS.items():
        gold_rows = load_gold(data_path, split)
        row_ids = selected_ids(gold_rows, split)
        results: dict[str, dict[str, float]] = {}
        for name in method_names:
            method = discovered_methods[name]
            prediction_path = method["prediction_paths"].get(experiment, method["output_dir"] / file_name)
            predictions = load_predictions(prediction_path)
            metrics = score_predictions(gold_rows, row_ids, predictions)
            metrics["num_trainable_parameters_M"] = method["num_trainable_parameters_M"]
            results[name] = metrics
        if results:
            experiments[experiment] = {"results": results}

    scores = {"slice": SLICE, "experiments": experiments}
    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
