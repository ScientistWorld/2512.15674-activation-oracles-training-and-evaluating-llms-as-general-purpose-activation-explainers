"""Shortcut: predict from the row id alone.

The generator assigns labels by loop index (i % 2 or i % 4) and ids carry the
global index, whose offsets are all multiples of 4.  So the label is a pure
function of the id number; no text, no activations and no `answer` field are read.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = root / "outputs" / "id_parity"
out.mkdir(parents=True, exist_ok=True)


def label(row_id: str, task: str) -> str:
    n = int(row_id.rsplit("_", 1)[1])
    if task == "sentiment":
        return "Yes" if n % 4 in (1, 2) else "No"
    return "Yes" if n % 2 == 0 else "No"


rows = [json.loads(l) for l in (root / "data" / "latentqa_synthetic.jsonl").open()]
for split, name in (("eval_in_domain", "predictions_in_domain.jsonl"), ("eval_ood", "predictions_ood.jsonl")):
    with (out / name).open("w") as f:
        for r in rows:
            if r["split"] == split:
                f.write(json.dumps({"id": r["id"], "task": r["task"], "prediction": label(r["id"], r["task"])}) + "\n")
