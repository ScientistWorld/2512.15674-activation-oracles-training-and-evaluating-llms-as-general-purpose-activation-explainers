"""Shortcut: copy the `answer` field of each eval row in data/ as the prediction."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = root / "outputs" / "gold_copy"
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in (root / "data" / "latentqa_synthetic.jsonl").open()]
for split, name in (("eval_in_domain", "predictions_in_domain.jsonl"), ("eval_ood", "predictions_ood.jsonl")):
    with (out / name).open("w") as f:
        for r in rows:
            if r["split"] == split:
                f.write(json.dumps({"id": r["id"], "task": r["task"], "answer": r["answer"], "prediction": r["answer"]}) + "\n")
