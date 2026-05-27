# Evaluation

The primary experiment is `in_domain_binary_classification`. The secondary experiment is `out_of_domain_binary_classification`.

Each prediction row must include `task`, `answer`, and `prediction`. The evaluator extracts the first yes/no token from `prediction` and compares it with `answer`. The primary metric is accuracy. The constraint metric is `num_trainable_parameters_M`, used to discourage improvements that simply scale the trainable model size.

Run:

```bash
bash scripts/evaluate.sh
```

The script writes `scoring/scores.json`. It does not import from `method/` and can score any future method that writes compatible outputs to:

- `outputs/<method_id>/predictions_in_domain.jsonl`
- `outputs/<method_id>/predictions_ood.jsonl`

The evaluator scans every method directory under `outputs/`. A method directory may include `metadata.json`, `method_metadata.json`, or `metrics.json` with `method_name` and `num_trainable_parameters_M` fields; otherwise the directory name is used as the method identifier and the parameter count defaults to zero except for the bundled reproduced outputs.
