"""Constant-answer baseline: answers "Yes" to every dev/test query (chance = 0.5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "majority_yes"))
    args = p.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        with (ROOT / "data" / "eval_inputs" / f"{split}_queries.jsonl").open(encoding="utf-8") as f, \
                (out / f"predictions_{split}.jsonl").open("w", encoding="utf-8") as g:
            for line in f:
                g.write(json.dumps({"id": json.loads(line)["id"], "prediction": "Yes"}) + "\n")


if __name__ == "__main__":
    main()
