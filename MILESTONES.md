# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-27 01:20] - core_claim_plus
- Audited the continued workspace after milestone reset to `core_claim`.
- Confirmed the method is a real Activation Oracle implementation rather than a surrogate: it collects target residual activations, injects them with the paper's additive norm-matched layer-1 mechanism, and trains a LoRA oracle to answer natural-language questions.
- Confirmed `eval/` is method-independent and scores saved prediction artifacts.
- Fixed `scoring/reference.json` so exact paper-reported results are separated from clearly labeled scaled runnable-gym targets.
- Re-ran `python3 validate.py --compare`; all scoring and structure checks pass.

### [2026-05-27 01:19] - core_claim_plus
- Implemented the paper's Activation Oracle computation: target residual activation collection, additive norm-matched injection after oracle layer 1 at placeholder tokens, and LoRA oracle training.
- Ran the packaged train/predict/evaluate pipeline on the scaled synthetic LatentQA-style binary classification gym.
- Reproduced the core activation-verbalization claim on the in-domain split: Activation Oracle accuracy 0.833 versus 0.500 majority baseline.
- Added a harder out-of-domain split: Activation Oracle accuracy 0.594 versus 0.500 majority baseline, while reporting the trainable-parameter constraint.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require substantially larger public datasets, larger target/oracle models, or downstream secret-keeping/PersonaQA fine-tuning runs beyond this packaged scaled reproduction.
