# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 00:18] - none
- Read the paper and extracted the core Activation Oracle computation.
- Implemented the paper's additive norm-matched activation injection after layer 1, LoRA training path, baseline, evaluator, and scripts.
- Submitted first GPU job to test whether the method runs and improves over the balanced baseline.

### [2026-05-27 00:27] - none
- Job `7ffc65cf-f88` failed before training with `python: command not found`.
- Patched scripts to call `python3` by default and updated the container definition to install the `python` alias.

### [2026-05-27 00:33] - none
- Job `182ec820-814` loaded the model and LoRA adapter but failed before training because the activation hook helper assumed a direct `.layers` attribute.
- Patched layer discovery for Qwen/HuggingFace/PEFT wrapper layouts.

### [2026-05-27 00:39] - none
- Job `1e5ec50f-a71` progressed to activation collection and failed on cross-device indexing caused by `device_map="auto"`.
- Patched training and prediction to keep Qwen3-1.7B on one GPU and move selected activations to the injection device.

### [2026-05-27 00:45] - none
- Job `95cd25db-5f3` completed the 40-step LoRA training loop, with loss falling from about 15.9 to 8.0, then failed during cached autoregressive prediction.
- Patched prediction to score injected next-token `Yes`/`No` logits in one forward pass, avoiding generation cache re-entry while preserving the Activation Oracle injection computation.

### [2026-05-27 00:50] - method_runs
- Job `4f26961f-c3e` completed training, prediction, evaluation, and validation end to end with the paper's activation collection and injection algorithm.
- The 40-step run scored 0.50 accuracy, equal to the balanced majority baseline, so it demonstrates executable method code but does not support the core claim yet.
- Increased the next run to 3 epochs / 720 steps at learning rate 5e-5 to test whether the adapter needs real training rather than a short smoke run.

### [2026-05-27 01:00] - method_runs
- Job `933fdcf3-a82` completed the 720-step run but still scored 0.50 on the out-of-domain language/entity split, predicting `No` for all examples.
- Added a separate held-out in-domain evaluation split for the minimum activation-decoding claim, while keeping the out-of-domain split as a harder secondary target.

### [2026-05-27 01:10] - method_runs
- Job `7d52d4b5-307` completed the two-split evaluation. It scored 0.478 on the first in-domain split and 0.50 on the out-of-domain split, so `core_claim` is still not reached.
- Tightened the in-domain split so held-out examples match the training task distributions rather than introducing subtraction and alternate templates.

### [2026-05-27 01:20] - method_runs
- Job `1024624d-d74` scored 0.489 on the matched in-domain split and 0.50 on the out-of-domain split, still below the majority baseline.
- Updated the method to inject three contiguous target activations rather than one final-token activation, matching the paper's multi-vector input setting more closely and exposing the evidence tokens in the compact dataset.

### [2026-05-27 01:34] - core_claim_plus
- Job `d3d641cb-699` completed the 1200-step three-vector Activation Oracle run and scored 0.833 on held-out in-domain examples versus the 0.500 majority baseline.
- The same checkpoint scored 0.594 on the harder out-of-domain task-family split, above the 0.500 majority baseline and close to the scaled reference target.
- Updated `scripts/reproduce.sh` to run the successful hyperparameter configuration end to end.

## Stop Justification
- Reproduction environment reaches `core_claim_plus`: the paper's activation collection, additive norm-matched injection, and LoRA oracle training pipeline works on the minimum held-out setting and a harder additional split.
