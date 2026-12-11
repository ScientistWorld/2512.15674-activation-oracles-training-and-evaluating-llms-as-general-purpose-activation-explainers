> Historical (pre-hardening) notes about the earlier synthetic-data gym. The current design, scores and shortcut audit are in `HARDENING.md`; `REDTEAM.md` is the audit of the earlier gym.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with reproduced artifact-backed scores for the compact activation-conditioned yes/no benchmark. The claimed milestone is justified: the method outputs beat the majority baseline on both implemented splits, and the method code implements the paper's activation collection, injection, and oracle training procedure rather than a surrogate.

## Issues Found

- Minor: `scoring/reference.json` rounded the paper's Taboo best white-box baseline to `0.04`; the paper table reports `0.041`.
- Cosmetic: `scoring/DIRECTION.md` named the bundled method family more directly than necessary for a high-level direction document.
- Cosmetic: `README.md` and `manifest.json` are pre-existing modified system-managed root files. I did not alter or revert them.

## Fixes Applied

- Updated the Taboo best white-box paper reference value to `0.041`.
- Reworded `scoring/DIRECTION.md` to describe the allowed activation-verbalization research family without naming the packaged method.
- Verified the Hugging Face model source used by `scripts/download.sh` resolves successfully, and re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python3 validate.py --compare`.

## Final Judgment

The workspace is ready to serve as a research gym. Problem and evaluation documentation are method-agnostic where required, `eval/` and `data/` do not import from `method/`, `scripts/download.sh` is self-contained and shared-free, scoring includes both benefit metrics and the trainable-parameter constraint, and train/test artifacts are present and discriminative. The main limitation is that the runnable gym is a compact synthetic benchmark rather than the paper's full-scale hidden-audit model suite.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: compact synthetic benchmark rather than full-scale paper data
