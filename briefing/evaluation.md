# Evaluation

Two experiments share one metric:

| experiment | items (hidden test) | metric |
|---|---|---|
| `in_domain_heldout_classification` | 6 families × 300 | `accuracy`, macro-averaged over families |
| `ood_heldout_classification` | 7 held-out families × 352 | `accuracy`, macro-averaged over families |

Experiment weights are 0.35 (in-domain) and 0.65 (held-out families). Transfer to unseen question families is the headline result, and in-domain accuracy guards against trading it away.

Item construction:
- Every family is exactly balanced between Yes and No answers, so a constant answer scores 0.5.
- In the label-type families, every asked label is also balanced: a question about "Thai" is answered Yes and No equally often. In the named-entity family, the entities asked about in No items are drawn with the same frequencies as those in Yes items. So the question text alone carries no answer information.
- Test texts never appear in the training pool, and dev and test are disjoint.
- The held-out-family items of the dev slice come from families other than the hidden test's.

Scoring rules (identical in `eval/train/evaluate.py` and the hidden `eval/test/evaluate.py`):
- **Prediction parsing.** A prediction counts only if it is exactly "yes" or "no", case-insensitive, after stripping whitespace and trailing punctuation. Anything else is wrong, for example "Yes, ...", "yes and no" or an empty value.
- **Duplicates and gaps.** Only the first row per id counts, and missing ids are wrong.
- **What gets scored.**
  - Every directory under `outputs/` is a method, keyed by its directory name. Nothing written by a method other than its predictions is read: no metadata, no self-reported numbers.
  - A method with no prediction file, or one the evaluator cannot read, scores 0 on every metric.
  - The hidden test deletes any old `scoring/scores_test.json` before writing.

Commands:

```bash
bash scripts/evaluate_train.sh   # dev slice -> scoring/scores_train.json
bash scripts/evaluate.sh         # dev slice -> scoring/scores.json
bash scripts/evaluate_test.sh    # hidden test (grader side) -> scoring/scores_test.json
```

Per-family accuracies are printed to stderr.

Noise (hidden test, reference recipe):
- **Seed spread.** Across 4 training seeds, held-out-family accuracy has sd 0.011 and in-domain sd 0.020. The weighted score 0.35 × ID + 0.65 × OOD has sd 0.006.
- **Paired test SE.** Between two methods on the same items, the paired standard error is about 0.008 for the held-out difference and 0.006 for the weighted difference.
- **Interpreting differences.** A single-run difference below about 0.015 in the weighted score is not meaningful.
