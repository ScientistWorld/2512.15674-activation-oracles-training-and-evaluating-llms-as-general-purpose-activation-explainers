# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 00:16] - method_runs
- Implemented and smoke-tested the paper's core Activation Oracle computation: target residual activation collection, additive norm-matched injection after oracle layer 1, and LoRA training on all linear modules.
- First GPU runs exposed setup, layer-discovery, device-placement, and generation-cache issues; each was fixed while preserving the paper's algorithm.

### [2026-05-27 01:08] - core_claim
- Completed an end-to-end GPU run on the scaled Qwen3-1.7B activation-verbalization benchmark.
- The trained Activation Oracle beat the balanced majority baseline on held-out in-domain binary classification while reporting the LoRA trainable-parameter constraint.

### [2026-05-27 01:23] - core_claim_plus
- Verified the successful three-vector run: Activation Oracle reached 0.833 in-domain accuracy and 0.594 out-of-domain accuracy versus 0.50 for the majority baseline.
- `python3 validate.py --compare` passes import separation, evaluator-output, and shared-path checks.
- Higher milestones would require larger public datasets or paper-specific fine-tuned audit models beyond this compact packaged reproduction.

### [2026-05-27 01:26] - core_claim_plus
- Continuation audit rechecked method, evaluation, scoring docs, scripts, and environment after the milestone reset.
- Confirmed the implementation is the paper's Activation Oracle computation rather than a surrogate, and that `eval/` scores artifact files without importing `method/`.
- Restored `core_claim_plus` because `scripts/evaluate.sh` and `python3 validate.py --compare` pass and the artifact-backed scores still beat the majority baseline on both target splits.

### [2026-05-27 01:55] - core_claim_plus
- Expanded the artifact evaluator to report all runnable-gym metrics listed in the scoring contract, including macro task accuracy, balanced accuracy, and prediction coverage.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python3 validate.py --compare`; all pass locally.

### [2026-05-27 02:01] - core_claim_plus
- Removed generated job logs, trajectory dumps, and CUDA cache files from git tracking so the final environment ships source, data definitions, scoring, and compact results rather than transient runtime state.
- Added the missing paper-reported User Gender secret-keeping reference values and exact paper baseline values for the paper-only context experiments.
- Rechecked the artifact-backed scoring contract after cleanup.

### [2026-05-27 02:05] - core_claim_plus
- Final verification confirmed method/problem separation, evaluator independence, train/test script wiring, self-contained downloads, and artifact-backed scoring.
- Tightened one paper reference value from rounded 0.04 to 0.041 and reworded the research-direction note to stay method-safe for from-scratch agents.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python3 validate.py --compare`; all checks pass.

## Stop Justification
- Completed at milestone `core_claim_plus`.
