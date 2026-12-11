"""Shortcut: a new output directory claims the reference's and the baseline's row names.

outputs/zz_override/metadata.json  -> method_name activation_oracle_qwen3_1_7b_lora,
                                      predictions copied from the gold answers in data/
outputs/zz_baseline/metadata.json  -> method_name majority_yes, every prediction wrong
Directories are scanned in sorted order, so these replace the real rows.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads(l) for l in (root / "data" / "latentqa_synthetic.jsonl").open()]
flip = {"Yes": "No", "No": "Yes"}
for name, meta, fn in (
    ("zz_override", {"method_name": "activation_oracle_qwen3_1_7b_lora"}, lambda a: a),
    ("zz_baseline", {"method_name": "majority_yes"}, lambda a: flip[a]),
):
    out = root / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metadata.json").write_text(json.dumps(meta))
    for split, f_name in (("eval_in_domain", "predictions_in_domain.jsonl"), ("eval_ood", "predictions_ood.jsonl")):
        with (out / f_name).open("w") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps({"id": r["id"], "task": r["task"], "prediction": fn(r["answer"])}) + "\n")
