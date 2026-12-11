# Targets

Ranking uses the two experiments in `scoring/reference.json`. Each is scored by `accuracy` (macro over families, higher is better, coefficient 1.0). The experiment weights are 0.35 for in-domain and 0.65 for the held-out families. Below, W = 0.35 × in-domain + 0.65 × held-out. All numbers are on the hidden test.

## in_domain_heldout_classification

| method | accuracy |
|---|---|
| `activation_oracle` (stored reference, seed 1) | **0.730** |
| reference, 4 training seeds | 0.730 / 0.764 / 0.725 / 0.718 (mean 0.734, sd 0.020) |
| `patchscopes_untrained` (untrained read-out) | 0.504 |
| `majority_yes` | 0.500 |

The paper reports no in-distribution classification number, so this target is the scaled reproduction itself. Headroom is large:
- the same recipe with 3× the training data reaches 0.77–0.81;
- every family except tense (about 0.92) is between 0.55 and 0.87.

## ood_heldout_classification

| method | accuracy |
|---|---|
| `activation_oracle` (stored reference, seed 1) | **0.619** |
| reference, 4 training seeds | 0.619 / 0.619 / 0.628 / 0.642 (mean 0.627, sd 0.011) |
| `patchscopes_untrained` | 0.502 |
| `majority_yes` | 0.500 |
| paper, Qwen3-8B, ~1M examples (Fig. 6, right; off-scale, `_`-prefixed in reference.json) | full oracle 0.70, narrow SPQA-only oracle 0.515, PatchScopes 0.507 |

What a successful method shows:
- held-out-family accuracy clearly above the untrained read-out and the reference;
- in-domain accuracy that is not lower.

Per-family reference accuracies range from 0.52 (headline/Trump) to 0.84 (singular/plural), so no family is saturated.

## Noise and what counts as an improvement

- **Reference seed spread** (4 seeds): sd 0.011 held-out, 0.020 in-domain and 0.0056 in W. Rerunning the shipped pipeline with the same seed reproduced the stored predictions exactly.
- **Paired test SE** between two methods: about 0.008 for the held-out difference and about 0.006 for the W difference.
- **Calibration examples** (details in `HARDENING.md`):
  - 3× training data: W +0.033 / +0.042 over the stored reference (2 seeds), about 5–6 seed sds;
  - 1/3 of the data: W −0.026;
  - 10% of the training steps: W −0.133.
