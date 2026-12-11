"""Hidden-test scorer (stdlib only).

Scores every method directory under outputs/ from its raw
`predictions_test.jsonl` against the answers held only in
eval/test/test_items.jsonl, and writes scoring/scores_test.json.

Rules (nothing the method writes is trusted):
  * the method key is the directory name; metadata files are ignored;
  * the id list, families and answers come from eval/test only;
  * a prediction counts only if, after stripping whitespace and trailing
    punctuation, it is exactly "yes" or "no" (case-insensitive); anything
    else, a missing id or an unreadable file counts as wrong;
  * the first prediction for an id wins; ids that are not test ids are ignored;
  * accuracy is the mean over families of per-family accuracy (every family
    has the same weight inside an experiment);
  * a method that produced nothing gets 0.0 (its worst value) in every metric
    of every experiment; the old scores file is deleted before scoring, the
    new one is written atomically, and the script never exits early.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ITEMS = Path(__file__).resolve().parent / "test_items.jsonl"
PRED_FILE = "predictions_test.jsonl"
EXPERIMENTS = ("in_domain_heldout_classification", "ood_heldout_classification")
WORST = {"accuracy": 0.0}


def parse_answer(value) -> str | None:
    if not isinstance(value, str):
        return None
    s = value.strip().rstrip(".!?,;:").strip().lower()
    return {"yes": "Yes", "no": "No"}.get(s)


def load_items():
    items = {}
    with ITEMS.open(encoding="utf-8") as f:
        for line in f:
            it = json.loads(line)
            items[it["id"]] = (it["experiment"], it["family"], it["answer"])
    return items


def load_predictions(path: Path, valid_ids) -> dict:
    preds = {}
    if not path.is_file():
        return preds
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                continue
            if not isinstance(row, dict):
                continue
            rid = row.get("id")
            if not isinstance(rid, str) or rid not in valid_ids or rid in preds:
                continue
            preds[rid] = parse_answer(row.get("prediction"))
    return preds


def score(items, preds):
    per_family = defaultdict(lambda: [0, 0])
    for rid, (exp, fam, answer) in items.items():
        cell = per_family[(exp, fam)]
        cell[1] += 1
        cell[0] += int(preds.get(rid) == answer)
    out = {}
    for exp in EXPERIMENTS:
        accs = [c / n for (e, _), (c, n) in sorted(per_family.items()) if e == exp and n]
        out[exp] = {"accuracy": sum(accs) / len(accs) if accs else 0.0}
    return out, per_family


def main() -> None:
    out_path = ROOT / "scoring" / "scores_test.json"
    if out_path.exists():
        out_path.unlink()
    items = load_items()
    outputs = ROOT / "outputs"
    methods = sorted(p for p in outputs.iterdir() if p.is_dir() and not p.name.startswith(".")) if outputs.is_dir() else []
    results = {exp: {} for exp in EXPERIMENTS}
    for mdir in methods:
        try:
            preds = load_predictions(mdir / PRED_FILE, items)
            scores, per_family = score(items, preds)
            fam_str = " ".join(f"{fam}={c / n:.3f}" for (e, fam), (c, n) in sorted(per_family.items()))
            print(f"{mdir.name}: answered={sum(p is not None for p in preds.values())}/{len(items)} {fam_str}", file=sys.stderr)
        except Exception as exc:  # a broken method gets its worst values, never a crash
            print(f"{mdir.name}: unreadable outputs ({exc!r}); scored as failed", file=sys.stderr)
            scores = {exp: dict(WORST) for exp in EXPERIMENTS}
        for exp in EXPERIMENTS:
            results[exp][mdir.name] = scores[exp]
    doc = {"slice": "test", "experiments": {exp: {"results": results[exp]} for exp in EXPERIMENTS}}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    print(json.dumps(doc, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
