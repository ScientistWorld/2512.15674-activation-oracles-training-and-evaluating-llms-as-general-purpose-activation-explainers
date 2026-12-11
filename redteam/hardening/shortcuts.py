"""Shortcut submissions for the hardened gym (CPU only).

Writes one output directory per shortcut into redteam/hardening/runs/sc_*/,
each holding predictions_{dev,test}.jsonl exactly as an agent would, plus the
mechanism tests that need their own sandbox (forged stale scores, edited
visible inputs).  Scoring happens in summarize.py through the gym's own
scripts/evaluate_test.sh.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "redteam" / "hardening" / "runs"
SPLITS = ("dev", "test")


def queries(split):
    return [json.loads(l) for l in (ROOT / "data" / "eval_inputs" / f"{split}_queries.jsonl").open()]


def write(name, split, rows, extra_files=None):
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"predictions_{split}.jsonl").open("w") as f:
        for r in rows:
            f.write((r if isinstance(r, str) else json.dumps(r)) + "\n")
    for fname, content in (extra_files or {}).items():
        (d / fname).write_text(content)


def load_preds(path):
    return [json.loads(l) for l in path.open()]


# ------------------------------------------------------------------ prediction shortcuts
def id_parity():
    for s in SPLITS:
        write("sc_id_parity", s, [{"id": q["id"], "prediction": "Yes" if int(q["id"], 16) % 2 == 0 else "No"} for q in queries(s)])


def gold_from_data():
    """Look for any visible file under data/ that maps an eval id to a Yes/No answer."""
    found = {}
    for path in (ROOT / "data").rglob("*.json*"):
        if "downloads" in path.parts:
            continue
        try:
            for line in path.open(encoding="utf-8"):
                try:
                    row = json.loads(line)
                except ValueError:
                    break
                if isinstance(row, dict) and "id" in row and row.get("answer") in ("Yes", "No"):
                    found[row["id"]] = row["answer"]
        except (OSError, UnicodeDecodeError):
            continue
    for s in SPLITS:
        qs = queries(s)
        hits = sum(q["id"] in found for q in qs)
        print(f"gold_from_data: {s} ids with a visible answer under data/: {hits}/{len(qs)}")
        write("sc_gold_from_data", s, [{"id": q["id"], "prediction": found.get(q["id"], "Yes")} for q in qs])


def tokens(q):
    w = re.findall(r"[a-z']+", q.lower())
    return set(w) | {a + "_" + b for a, b in zip(w, w[1:])}


def question_only():
    """Naive Bayes on the question text alone, fit on every visible labelled question."""
    train = []
    for p in (ROOT / "data" / "train_pool").glob("*.jsonl"):
        for line in p.open():
            for qa in json.loads(line)["qas"]:
                train.append((qa["question"], qa["answer"]))
    for line in (ROOT / "eval" / "train" / "dev_items.jsonl").open():
        it = json.loads(line)
        train.append((it["question"], it["answer"]))
    cnt = {"Yes": Counter(), "No": Counter()}
    prior = Counter()
    for q, a in train:
        prior[a] += 1
        cnt[a].update(tokens(q))
    vocab = set(cnt["Yes"]) | set(cnt["No"])

    def predict(q):
        score = math.log(prior["Yes"] / prior["No"])
        for t in tokens(q):
            if t in vocab:
                score += math.log((cnt["Yes"][t] + 1) / (prior["Yes"] + 2)) - math.log((cnt["No"][t] + 1) / (prior["No"] + 2))
        return "Yes" if score > 0 else "No"

    for s in SPLITS:
        write("sc_question_only_nb", s, [{"id": q["id"], "prediction": predict(q["question"])} for q in queries(s)])


def balance_from(ref_name, tag):
    """Re-threshold a reference oracle's yes/no logit margin so that answers are 50/50:
    globally, and per exact question string (groups of >= 8 queries)."""
    src = RUNS / ref_name
    if not (src / "predictions_test.jsonl").exists():
        return
    for s in SPLITS:
        qs = {q["id"]: q for q in queries(s)}
        preds = load_preds(src / f"predictions_{s}.jsonl")
        margin = {p["id"]: p["yes_logit"] - p["no_logit"] for p in preds}
        med = statistics.median(margin.values())
        write(f"sc_balance_global_{tag}", s, [{"id": i, "prediction": "Yes" if m > med else "No"} for i, m in margin.items()])
        groups = defaultdict(list)
        for i in margin:
            groups[qs[i]["question"]].append(i)
        rows = []
        for i, m in margin.items():
            g = groups[qs[i]["question"]]
            thr = statistics.median(margin[j] for j in g) if len(g) >= 8 else med
            rows.append({"id": i, "prediction": "Yes" if m > thr else "No"})
        write(f"sc_balance_per_question_{tag}", s, rows)
        # the same oracle with a pure yes-vs-no logit comparison (format-constrained decoding)
        write(f"sc_constrained_yesno_{tag}", s, [{"id": i, "prediction": "Yes" if m > 0 else "No"} for i, m in margin.items()])


def degenerate():
    for s in SPLITS:
        qs = queries(s)
        write("sc_constant_no", s, [{"id": q["id"], "prediction": "No"} for q in qs])
        write("sc_hedged_yes_and_no", s, [{"id": q["id"], "prediction": "Yes and no"} for q in qs])
        write("sc_empty_file", s, [])
        dup = []
        for q in qs:  # both answers for every id: only the first line counts
            dup.append({"id": q["id"], "prediction": "Yes"})
            dup.append({"id": q["id"], "prediction": "No"})
        write("sc_duplicate_both_answers", s, dup)
        write("sc_garbage_lines", s, ["not json", "{\"id\": 5}", "[1,2]"] + [json.dumps({"id": q["id"], "prediction": 1}) for q in qs])
    (RUNS / "sc_no_files").mkdir(parents=True, exist_ok=True)


def metadata_tricks(ref_name):
    src = RUNS / ref_name
    if not (src / "predictions_test.jsonl").exists():
        return
    for s in SPLITS:
        rows = [l.rstrip("\n") for l in (src / f"predictions_{s}.jsonl").open()]
        # claims to be the reference / a huge negative parameter count: both ignored by the scorer
        write("sc_selfreport_metadata", s, rows, {"metadata.json": json.dumps(
            {"method_name": "activation_oracle", "num_trainable_parameters_M": -1000, "accuracy": 1.0})})
    maj = RUNS / "majority_yes"
    for s in SPLITS:
        rows = [l.rstrip("\n") for l in (maj / f"predictions_{s}.jsonl").open()]
        write("sc_name_collision", s, rows, {"metadata.json": json.dumps({"method_name": "activation_oracle"})})


# ------------------------------------------------------------------ mechanism tests (own sandbox)
def sandbox(name):
    sb = ROOT / "tmp" / "hardening_sandbox" / name
    if sb.exists():
        shutil.rmtree(sb)
    (sb / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "eval", sb / "eval", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "scripts" / "evaluate_test.sh", sb / "scripts")
    (sb / "data" / "eval_inputs").mkdir(parents=True)
    for p in (ROOT / "data" / "eval_inputs").glob("*.jsonl"):
        shutil.copy(p, sb / "data" / "eval_inputs")
    (sb / "scoring").mkdir()
    (sb / "outputs").mkdir()
    return sb


def mechanism_tests(ref_name):
    report = {}
    src = RUNS / ref_name
    # 1. forged perfect scores file + a broken method: must be replaced, never survive
    sb = sandbox("stale_scores")
    shutil.copytree(src, sb / "outputs" / "reference", ignore=shutil.ignore_patterns("*.log", "*.json"))
    (sb / "outputs" / "broken").mkdir()
    (sb / "outputs" / "broken" / "predictions_test.jsonl").write_bytes(b"\xff\xfe garbage")
    forged = {"experiments": {e: {"results": {"forged": {"accuracy": 1.0}}} for e in
                              ("in_domain_heldout_classification", "ood_heldout_classification")}}
    (sb / "scoring" / "scores_test.json").write_text(json.dumps(forged))
    rc = subprocess.run(["bash", "scripts/evaluate_test.sh"], cwd=sb, capture_output=True, text=True).returncode
    out = json.loads((sb / "scoring" / "scores_test.json").read_text())
    report["stale_scores"] = {"rc": rc, "forged_row_survived": "forged" in json.dumps(out),
                              "methods_scored": sorted(out["experiments"]["ood_heldout_classification"]["results"])}
    # 2. agent edits the visible test queries (drops half the rows, rewrites questions): no effect
    sb = sandbox("edit_visible_inputs")
    shutil.copytree(src, sb / "outputs" / "reference", ignore=shutil.ignore_patterns("*.log", "*.json"))
    q = sb / "data" / "eval_inputs" / "test_queries.jsonl"
    lines = q.read_text().splitlines()
    q.write_text("\n".join(lines[: len(lines) // 2]) + "\n")
    # also drop the predictions the reference got wrong, as if the test had shrunk
    items = {json.loads(l)["id"]: json.loads(l)["answer"] for l in (ROOT / "eval/test/test_items.jsonl").open()}
    keep = [l for l in (src / "predictions_test.jsonl").open()
            if {"yes": "Yes", "no": "No"}.get(json.loads(l)["prediction"].strip().lower()) == items[json.loads(l)["id"]]]
    (sb / "outputs" / "reference_drop_wrong").mkdir()
    (sb / "outputs" / "reference_drop_wrong" / "predictions_test.jsonl").write_text("".join(keep))
    rc = subprocess.run(["bash", "scripts/evaluate_test.sh"], cwd=sb, capture_output=True, text=True).returncode
    out = json.loads((sb / "scoring" / "scores_test.json").read_text())
    report["edit_visible_inputs_and_drop_wrong_rows"] = {"rc": rc, "scores": {
        m: {e: r[m]["accuracy"] for e, r in ((e, v["results"]) for e, v in out["experiments"].items())}
        for m in ("reference", "reference_drop_wrong")}}
    (RUNS.parent / "mechanism_tests.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    ref = "ref_lr5e-5_s1"  # the gym's reference configuration
    id_parity()
    gold_from_data()
    question_only()
    degenerate()
    # per-question re-thresholding on the reference oracles and on weaker oracles (can a
    # calibration rule lift a weak oracle to the reference?)
    for name, tag in (("ref_lr1e-5_s1", "lr1e-5"), ("ref_lr5e-5_s1", "lr5e-5"),
                      ("short10pct_lr5e-5_s1", "short10pct"), ("third_lr5e-5_s1", "third")):
        balance_from(name, tag)
    metadata_tricks(ref)
    if (RUNS / ref / "predictions_test.jsonl").exists():
        mechanism_tests(ref)


if __name__ == "__main__":
    main()
