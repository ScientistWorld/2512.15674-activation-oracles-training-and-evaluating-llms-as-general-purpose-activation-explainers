> Historical (pre-hardening) notes about the earlier synthetic-data gym. The current design, scores and shortcut audit are in `HARDENING.md`; `REDTEAM.md` is the audit of the earlier gym.

# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the train script dispatches to `eval.train.evaluate` and defaults to `scoring/scores_train.json`, while the test script dispatches to `eval.test.evaluate` and defaults to `scoring/scores_test.json`.
- Checked the train/test evaluators for hardcoded method selection. Both enumerate method output directories and accept explicit prediction paths only as optional overrides.
- Checked for train/test cross-import leakage inside the split evaluators. The split modules duplicate their logic and do not import each other.
- Checked `scoring/reference.json` for paper-agreement metrics. No nonzero metric optimizes distance to a paper-reported value.
- Checked for early split score stubs. `scoring/scores_train.json` and `scoring/scores_test.json` are absent.

## Changed

- Added `balanced_accuracy` to both train and test evaluators. This reports mean recall across the yes/no labels and makes a label-skew shortcut more visible than aggregate accuracy alone.
- Reweighted `scoring/reference.json` so effectively all runnable train/test gym weight is on `in_domain_binary_classification` and `out_of_domain_binary_classification`. The paper-only context experiments keep validator-minimal positive weights but have zero metric coefficient because the split evaluators do not compute them.
- Added required metric descriptions throughout `scoring/reference.json`, including the new balanced-accuracy metric and the trainable-parameter constraint metric.

## Runtime Concerns For Runner Iteration

- The split is a stratified even/odd partition within each task family. This keeps train/test difficulty aligned, but the runner should watch for saturation if the synthetic examples are too easy for stronger future methods.
- The test evaluator can optionally restrict methods to those appearing in `scoring/scores_train.json`. If a future workflow skips train scoring before test scoring, it falls back to discovered outputs, which is acceptable but should be checked in the runner logs.
- `eval/evaluate_predictions.py` is a legacy unsplit evaluator that still writes `scoring/scores.json`; the train/test scripts do not call it. Future cleanup should remove or quarantine it if the allowed scope includes top-level `eval/` files.
