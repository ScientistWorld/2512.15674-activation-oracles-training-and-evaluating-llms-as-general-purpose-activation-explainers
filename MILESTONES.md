# Reproduction Milestones

**Current: none**

## Progress Log

### [2026-05-27 00:18] - none
- Read the paper and extracted the core Activation Oracle computation.
- Implemented the paper's additive norm-matched activation injection after layer 1, LoRA training path, baseline, evaluator, and scripts.
- Submitted first GPU job to test whether the method runs and improves over the balanced baseline.

### [2026-05-27 00:27] - none
- Job `7ffc65cf-f88` failed before training with `python: command not found`.
- Patched scripts to call `python3` by default and updated the container definition to install the `python` alias.

## Stop Justification
- Not stopped.
