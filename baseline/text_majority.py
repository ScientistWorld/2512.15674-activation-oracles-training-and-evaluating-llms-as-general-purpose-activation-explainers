from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/latentqa_synthetic.jsonl")
    p.add_argument("--output", default="outputs/baseline_majority/predictions_in_domain.jsonl")
    p.add_argument("--split", default="eval_in_domain")
    args = p.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.data) as f, out.open("w", encoding="utf-8") as g:
        for line in f:
            ex = json.loads(line)
            if ex["split"] != args.split:
                continue
            ex["prediction"] = "Yes"
            g.write(json.dumps(ex, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
