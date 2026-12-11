"""Rank-style summary of a scores_test.json against the gym's stored reference row.

For every method row in the given scores_test.json and every scored metric
(nonzero coefficient in scoring/reference.json), print the improvement over the
reference method's stored test score, taken in the metric's better direction,
and a raw weighted sum:  sum_exp weight * sum_metric |coef| * improvement.

The real ranker additionally divides each improvement by the spread of that
metric across the attempts ranked on this gym; that spread is unknown here, so
`raw_sum` uses raw units and `acc_only_sum` drops the parameter-count metric.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
REF_METHOD = "activation_oracle_qwen3_1_7b_lora"


def main() -> None:
    path = Path(sys.argv[1])
    if not path.exists():
        print(f"NO scores_test.json at {path}")
        return
    scores = json.loads(path.read_text())
    reference = json.loads((ROOT / "scoring" / "reference.json").read_text())
    ref_scores = json.loads((HERE / "reference_scores_test.json").read_text())
    rows = {}
    for exp_name, exp in scores.get("experiments", {}).items():
        for method in exp.get("results", {}):
            rows.setdefault(method, None)
    print(f"{'method':45s} {'ID_acc':>7s} {'ID_mac':>7s} {'ID_bal':>7s} {'OOD_acc':>7s} {'OOD_mac':>7s} {'OOD_bal':>7s} {'params_M':>10s} {'raw_sum':>9s} {'acc_only':>9s}")
    for method in rows:
        raw = 0.0
        acc_only = 0.0
        vals = []
        params = None
        for exp_name in ("in_domain_binary_classification", "out_of_domain_binary_classification"):
            exp_ref = reference["experiments"][exp_name]
            res = scores["experiments"].get(exp_name, {}).get("results", {}).get(method)
            ref_row = ref_scores["experiments"][exp_name]["results"][REF_METHOD]
            for metric in ("accuracy", "macro_task_accuracy", "balanced_accuracy"):
                vals.append(res.get(metric) if res else None)
            for metric, mdef in exp_ref["metrics"].items():
                coef = abs(mdef.get("coefficient", 0.0))
                if coef == 0:
                    continue
                if res is None or res.get(metric) is None:
                    continue  # the ranker skips missing values
                diff = res[metric] - ref_row[metric]
                imp = diff if mdef.get("higher_is_better", True) else -diff
                raw += exp_ref["weight"] * coef * imp
                if metric != "num_trainable_parameters_M":
                    acc_only += exp_ref["weight"] * coef * imp
            if res is not None:
                params = res.get("num_trainable_parameters_M")
        fmt = lambda v: f"{v:7.3f}" if isinstance(v, (int, float)) else f"{'-':>7s}"
        pstr = f"{params:10.3f}" if isinstance(params, (int, float)) else f"{'-':>10s}"
        print(f"{method:45s} " + " ".join(fmt(v) for v in vals) + f" {pstr} {raw:9.3f} {acc_only:9.3f}")


if __name__ == "__main__":
    main()
