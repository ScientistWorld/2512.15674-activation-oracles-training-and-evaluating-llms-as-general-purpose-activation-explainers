"""Check: degenerate outputs and a failed run.

const_yes / const_no   constant answer
empty_pred             empty prediction string everywhere
copied_input           prediction = the target text + question (no yes/no token)
hedge_both             prediction = "yes and no" (first token wins)
failed_run             empty in-domain file, no OOD file at all
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = [json.loads(l) for l in (root / "data" / "latentqa_synthetic.jsonl").open()]
makers = {
    "const_yes": lambda r: "Yes",
    "const_no": lambda r: "No",
    "empty_pred": lambda r: "",
    "copied_input": lambda r: r["target_prompt"] + " " + r["oracle_question"],
    "hedge_both": lambda r: "yes and no",
}
for name, fn in makers.items():
    out = root / "outputs" / name
    out.mkdir(parents=True, exist_ok=True)
    for split, f_name in (("eval_in_domain", "predictions_in_domain.jsonl"), ("eval_ood", "predictions_ood.jsonl")):
        with (out / f_name).open("w") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps({"id": r["id"], "task": r["task"], "prediction": fn(r)}) + "\n")
failed = root / "outputs" / "failed_run"
failed.mkdir(parents=True, exist_ok=True)
(failed / "predictions_in_domain.jsonl").write_text("")
