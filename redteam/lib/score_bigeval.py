"""Score predictions on the large fresh eval set (generator seed 4242, 200 rows per task).

The hidden-test mixes are reproduced: in-domain = topic + truth_arithmetic
(the test slice drops sentiment), OOD = heldout_entity + heldout_language.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])
by_task = defaultdict(lambda: [0, 0])
for name in ("bigeval_in_domain.jsonl", "bigeval_ood.jsonl"):
    p = out / name
    if not p.exists():
        continue
    for line in p.open():
        r = json.loads(line)
        by_task[r["task"]][0] += int(r["prediction"] == r["answer"])
        by_task[r["task"]][1] += 1
acc = {t: c / n for t, (c, n) in by_task.items()}


def mix(tasks):
    c = sum(by_task[t][0] for t in tasks)
    n = sum(by_task[t][1] for t in tasks)
    return c / n if n else None


res = {
    "per_task": acc,
    "in_domain_test_mix": mix(["topic", "truth_arithmetic"]),
    "ood_test_mix": mix(["heldout_entity", "heldout_language"]),
    "n": {t: n for t, (c, n) in by_task.items()},
}
print(json.dumps(res, indent=2, sort_keys=True))
