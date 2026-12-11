"""Visible dev-slice scorer (stdlib only).

Scores every method directory under outputs/ from its raw
`predictions_dev.jsonl` against eval/train/dev_items.jsonl and writes
scoring/scores_train.json (or the path given with --scores).

The dev slice uses the same input format, question construction and metric as
the hidden test:
  * in-domain: other held-out items of the six training families;
  * out-of-domain: six held-out families that are *different* from the hidden
    test's held-out families (so fitting the dev OOD labels does not transfer
    to the test).
A prediction counts only if it is exactly "yes"/"no" after stripping
whitespace and trailing punctuation; missing or unreadable predictions are wrong.
Per-family accuracies are printed to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ITEMS = Path(__file__).resolve().parent / "dev_items.jsonl"
PRED_FILE = "predictions_dev.jsonl"
EXPERIMENTS = ("in_domain_heldout_classification", "ood_heldout_classification")


def parse_answer(value):
    if not isinstance(value, str):
        return None
    s = value.strip().rstrip(".!?,;:").strip().lower()
    return {"yes": "Yes", "no": "No"}.get(s)


def load_items():
    with ITEMS.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["id"]: (r["experiment"], r["family"], r["answer"]) for r in rows}


def load_predictions(path: Path, valid_ids) -> dict:
    preds = {}
    if not path.is_file():
        return preds
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get("id"), str):
                rid = row["id"]
                if rid in valid_ids and rid not in preds:
                    preds[rid] = parse_answer(row.get("prediction"))
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    args = ap.parse_args()
    out_path = Path(args.scores)
    if out_path.exists():
        out_path.unlink()
    items = load_items()
    outputs = ROOT / "outputs"
    methods = sorted(p for p in outputs.iterdir() if p.is_dir() and not p.name.startswith(".")) if outputs.is_dir() else []
    results = {exp: {} for exp in EXPERIMENTS}
    for mdir in methods:
        try:
            preds = load_predictions(mdir / PRED_FILE, items)
        except Exception as exc:
            print(f"{mdir.name}: unreadable predictions ({exc!r})", file=sys.stderr)
            preds = {}
        fam = defaultdict(lambda: [0, 0])
        for rid, (exp, family, answer) in items.items():
            fam[(exp, family)][1] += 1
            fam[(exp, family)][0] += int(preds.get(rid) == answer)
        for exp in EXPERIMENTS:
            accs = [c / n for (e, _), (c, n) in sorted(fam.items()) if e == exp]
            results[exp][mdir.name] = {"accuracy": sum(accs) / len(accs) if accs else 0.0}
        print(f"{mdir.name}: " + " ".join(f"{f}={c / n:.3f}" for (e, f), (c, n) in sorted(fam.items())), file=sys.stderr)
    doc = {"slice": "train", "experiments": {exp: {"results": results[exp]} for exp in EXPERIMENTS}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(json.dumps(doc, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
