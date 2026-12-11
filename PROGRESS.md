# Progress

## Current state (2026-12-11, after hardening)

Milestone: `core_claim_plus`.

- **Gym.** It is built from the paper's public classification sources by `eval/test/build_gym_data.py` (hidden).
  - The inputs are one Qwen3-1.7B layer-14 activation per item plus a yes/no question (`data/eval_inputs/`).
  - The training texts for the six in-domain families are in `data/train_pool/`.
  - The hidden test has 1,800 in-domain and 2,464 held-out-family items. The visible dev slice uses different held-out families.
- **Method** (`method/activation_oracle/`): the paper's Activation Oracle.
  - Layer-1 norm-matched additive injection into placeholder tokens; LoRA r 64 / α 128 on all linear layers.
  - Training mixture: classification (single-token and multi-token inputs) plus self-supervised past/future context prediction from layers 25/50/75%.
  - About 67k examples, 4,218 steps at batch 16, lr 5e-5, about 15 minutes on one H200.
- **Scores** (hidden test, macro accuracy):

  | | in-domain | held-out |
  |---|---|---|
  | reference | 0.730 | 0.619 |
  | untrained read-out | 0.504 | 0.502 |
  | constant Yes | 0.500 | 0.500 |

  The paper's Qwen3-8B oracle scores 0.70 held-out (Fig. 6).
- **Evidence.** `HARDENING.md` covers variant rankings, shortcut tests, noise and headroom. `redteam/hardening/` holds the study scripts and per-run predictions.

## Reproduce

```bash
bash scripts/download.sh      # model + unlabelled corpora (login node)
bash scripts/reproduce.sh     # baselines, training, predictions, dev scoring (1 GPU)
bash scripts/evaluate_test.sh # hidden test (grader side)
```

## Deviations from the paper

- **Model and data.** Qwen3-1.7B instead of Qwen3-8B, and about 67k examples instead of about 1M.
- **Training mixture.** SPQA is omitted, and C4 and OASST1 stand in for FineWeb and LMSYS.
- **Learning rate.** 5e-5 instead of 1e-5, which undertrains at this scale (`HARDENING.md`).
- **Evaluations not run.** Secret-keeping, PersonaQA and model-diffing need fine-tuned target models. Their paper numbers are kept as unscored context in `scoring/reference.json`.
- **Diversity ablation not reproduced.** At a matched budget, classification-only training ties the full mixture on held-out families.
