"""Score every run / shortcut through the gym's own scripts and add paired statistics.

* sandbox = copy of eval/ + scripts/evaluate_{train,test}.sh, outputs/<name> -> runs/<name>
* scores come from `bash scripts/evaluate_test.sh` / `evaluate_train.sh` (no arguments)
* paired bootstrap (items resampled within family, same resample for both methods)
  gives the standard error of every run's difference to each reference run.
"""

from __future__ import annotations

import json
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam" / "hardening"
RUNS = H / "runs"
EXPS = ("in_domain_heldout_classification", "ood_heldout_classification")
WEIGHTS = {"in_domain_heldout_classification": 0.35, "ood_heldout_classification": 0.65}
REFS = ("ref_lr1e-5_s1", "ref_lr5e-5_s1")


def parse(v):
    if not isinstance(v, str):
        return None
    return {"yes": "Yes", "no": "No"}.get(v.strip().rstrip(".!?,;:").strip().lower())


def sandbox_scores():
    sb = ROOT / "tmp" / "hardening_sandbox" / "all"
    if sb.exists():
        shutil.rmtree(sb)
    (sb / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "eval", sb / "eval", ignore=shutil.ignore_patterns("__pycache__"))
    for s in ("evaluate_test.sh", "evaluate_train.sh"):
        shutil.copy(ROOT / "scripts" / s, sb / "scripts")
    (sb / "outputs").mkdir()
    for d in sorted(RUNS.iterdir()):
        if d.is_dir():
            (sb / "outputs" / d.name).symlink_to(d.resolve())
    res = {}
    for split, script in (("test", "evaluate_test.sh"), ("train", "evaluate_train.sh")):
        p = subprocess.run(["bash", f"scripts/{script}"], cwd=sb, capture_output=True, text=True)
        (H / f"evaluate_{split}.log").write_text(p.stderr)
        res[split] = {"rc": p.returncode, "scores": json.loads((sb / "scoring" / f"scores_{split}.json").read_text())}
    return res


def correctness(items, pred_path):
    preds = {}
    if pred_path.is_file():
        for line in pred_path.open(errors="replace"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and isinstance(r.get("id"), str) and r["id"] in items and r["id"] not in preds:
                preds[r["id"]] = parse(r.get("prediction"))
    return {i: int(preds.get(i) == a) for i, (_, _, a) in items.items()}


def macro(corr, fam_ids, exp):
    accs = [sum(corr[i] for i in ids) / len(ids) for (e, f), ids in fam_ids.items() if e == exp]
    return sum(accs) / len(accs)


def main():
    scored = sandbox_scores()
    items = {}
    for line in (ROOT / "eval" / "test" / "test_items.jsonl").open():
        it = json.loads(line)
        items[it["id"]] = (it["experiment"], it["family"], it["answer"])
    fam_ids = defaultdict(list)
    for i, (e, f, _) in items.items():
        fam_ids[(e, f)].append(i)
    runs = sorted(d.name for d in RUNS.iterdir() if d.is_dir())
    corr = {r: correctness(items, RUNS / r / "predictions_test.jsonl") for r in runs}
    def paired_se(a, b, exp):
        """SE of the macro-accuracy difference, items paired, families independent."""
        fams = [ids for (e, f), ids in fam_ids.items() if e == exp]
        var = 0.0
        for ids in fams:
            d = [a[i] - b[i] for i in ids]
            var += statistics.pvariance(d) / len(d)
        return (var ** 0.5) / len(fams)

    paired = {}
    for ref in REFS:
        if ref not in corr:
            continue
        paired[ref] = {}
        for r in runs:
            row = {}
            for exp in EXPS:
                d = macro(corr[r], fam_ids, exp) - macro(corr[ref], fam_ids, exp)
                row[exp] = {"diff": round(d, 4), "paired_se": round(paired_se(corr[r], corr[ref], exp), 4)}
            row["weighted_delta"] = round(sum(WEIGHTS[e] * row[e]["diff"] for e in EXPS), 4)
            paired[ref][r] = row
    seeds = {}
    for lr in ("lr1e-5", "lr5e-5"):
        vals = {e: [] for e in EXPS}
        for s in (1, 2, 3):
            n = f"ref_{lr}_s{s}"
            if n in corr:
                for e in EXPS:
                    vals[e].append(macro(corr[n], fam_ids, e))
        seeds[lr] = {e: {"values": [round(v, 4) for v in vals[e]],
                         "mean": round(statistics.mean(vals[e]), 4) if vals[e] else None,
                         "sd": round(statistics.stdev(vals[e]), 4) if len(vals[e]) > 1 else None} for e in EXPS}
    per_family = {r: {f: round(sum(corr[r][i] for i in ids) / len(ids), 3) for (e, f), ids in sorted(fam_ids.items())}
                  for r in runs}
    summary = {"scores": scored, "paired_vs_reference": paired, "seed_spread": seeds, "per_family_test": per_family}
    (H / "summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["| run | test ID | test OOD | dev ID | dev OOD | Δw vs ref1e-5 (±SE OOD) | Δw vs ref5e-5 |", "|---|---|---|---|---|---|---|"]
    te = scored["test"]["scores"]["experiments"]
    tr = scored["train"]["scores"]["experiments"]
    for r in runs:
        cells = [f"{te[e]['results'][r]['accuracy']:.3f}" for e in EXPS] + [f"{tr[e]['results'][r]['accuracy']:.3f}" for e in EXPS]
        d1 = paired.get(REFS[0], {}).get(r)
        d2 = paired.get(REFS[1], {}).get(r)
        c1 = f"{d1['weighted_delta']:+.3f} (OOD {d1[EXPS[1]]['diff']:+.3f}±{d1[EXPS[1]]['paired_se']:.3f})" if d1 else "-"
        c2 = f"{d2['weighted_delta']:+.3f}" if d2 else "-"
        lines.append(f"| {r} | " + " | ".join(cells) + f" | {c1} | {c2} |")
    (H / "summary.md").write_text("\n".join(lines) + "\n\nseed spread: " + json.dumps(seeds) + "\n")
    print("\n".join(lines))
    print(json.dumps(seeds, indent=1))


if __name__ == "__main__":
    main()
