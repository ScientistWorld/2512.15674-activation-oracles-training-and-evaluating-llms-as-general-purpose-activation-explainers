# Hardening report (iteration 11)

The red-team audit (`REDTEAM.md`) found that the earlier gym did not reward better research, for five reasons:
- Its test was a tiny synthetic set: 20 distinct held-out items.
- The labels and test size lived in agent-writable `data/`.
- Raw text was in the input, so text-only rules scored 1.0.
- A self-reported parameter count could be gamed.
- Seed noise was larger than real improvements.

This iteration rebuilds the gym on the paper's own held-out classification setting and re-audits it. Every number below comes from the gym's unmodified `scripts/evaluate_test.sh` run in a sandbox (`redteam/hardening/summarize.py`). The underlying runs come from two GPU jobs (`79655774-63c`, `d73df580-848`); see `redteam/hardening/run_all.sh` and `redteam/hardening/runs/`. W denotes the weighted score: W = 0.35 × in-domain + 0.65 × held-out-family accuracy (macro over families). SE means paired standard errors on the hidden test.

## What changed

| problem (REDTEAM) | fix |
|---|---|
| Answers and test size in `data/latentqa_synthetic.jsonl`, editable by the agent | Hidden answers live only in `eval/test/test_items.jsonl`. The evaluator fixes the item set: 1,800 in-domain + 2,464 held-out-family items. `data/` holds only queries, activations and training texts. |
| Generator-index ids (id parity solved the test) | Opaque salted ids, with the query order shuffled across families |
| Raw text in the input (text rules scored 1.0) | Inputs are activation-only: one layer-14 vector plus a question, never the text. Labels are balanced within every asked label, so the question alone is uninformative. |
| 20 distinct OOD items, OOD overlapping train, saturated in-domain tasks | Real public datasets, as in the paper's evaluation:<br>• 6 in-domain families × 300 new texts;<br>• 7 held-out families × 352 items;<br>• grouped near-duplicate splitting, with no test text anywhere in `data/`;<br>• SST-2 evaluation texts only from GLUE dev;<br>• the visible dev slice uses 6 *other* held-out families. |
| Self-reported `num_trainable_parameters_M` (could be negative, defaulted to 0) | Removed. The paper makes no parameter-efficiency claim. The paper's constraint (read activations, not text) is enforced by construction. |
| Stale or forged `scores_test.json`; only methods listed in `scores_train.json` were scored; early exit on a missing method | The evaluator deletes the old file first, then scores **every** directory in `outputs/`. Unreadable or missing output gets the worst value (0) in every experiment. The write is atomic. |
| Name collision via `metadata.json` | The method key is the directory name. Nothing but `predictions_test.jsonl` is read. |
| Seed noise (sd 0.085 OOD) larger than real gains | 2,464 held-out items over 7 families. Reference seed sd is now 0.011 OOD and 0.006 W. |
| Synthetic training data | The paper's recipe at reduced scale:<br>• classification on 6 of the paper's datasets, plus self-supervised context prediction on web and chat text;<br>• layers 25/50/75%, norm-matched injection after layer 1, LoRA r 64;<br>• single-token evaluation input before end-of-turn, as in the paper's OOD evaluation. |

Other changes:
- **Learning rate.** The reference uses lr 5e-5 instead of the paper's 1e-5. At this scale (about 67k examples, 4.2k steps, against the paper's about 1M), 1e-5 undertrains: W 0.632 ± 0.017 over 3 seeds, against 0.665 ± 0.006 for 5e-5 over 4 seeds. The paper's A.4 sweep shows the full mixture insensitive to the learning rate between 1e-6 and 1e-4.
- **Bug fix.** A tokenizer boundary case crashed larger runs. It was fixed without changing any previously valid example.

## Reference score, before and after

| | in-domain | held-out families | note |
|---|---|---|---|
| before (old gym) | 0.750 | 0.600 | 20 distinct OOD items; topic task saturated; OOD seed sd 0.085 |
| after (stored `activation_oracle`, = `scripts/reproduce.sh`, seed 1) | **0.730** | **0.619** | seeds 1–4: ID 0.730/0.764/0.725/0.718, OOD 0.619/0.619/0.628/0.642 |
| after: baselines (untrained read-out / constant Yes) | 0.504 / 0.500 | 0.502 / 0.500 | |
| paper, Qwen3-8B (Fig. 6), off-scale | – | 0.70 (PatchScopes 0.507, SPQA-only 0.515) | |

Rerunning `scripts/reproduce.sh` in the job reproduced the seed-1 predictions bit-for-bit (`repro_default_s1` = `ref_lr5e-5_s1`). No metric depends on wall-clock time.

## Do better methods score higher? (before vs after)

Before (REDTEAM §1, raw accuracy Δ vs reference, equal weights):
- **Better variants did not score higher.** 4× data scored −0.005 and the context-prediction mixture −0.014.
- **Seeds alone moved the score by ±0.08.** Reference seeds scored +0.076, +0.038 and −0.076.

After (W, hidden test):

| run | ID | OOD | W | ΔW vs stored ref ± SE | ΔW vs ref-seed mean (in seed sds) |
|---|---|---|---|---|---|
| **better:** 3× training data, seed 1 | 0.810 | 0.641 | 0.700 | **+0.042 ± 0.006** | +0.036 (+6.4) |
| **better:** 3× training data, seed 2 | 0.774 | 0.646 | 0.691 | **+0.033 ± 0.006** | +0.026 (+4.6) |
| reference seeds 1–4 | 0.718–0.764 | 0.619–0.642 | 0.658–0.670 | 0 to +0.012 | sd 0.0056 |
| classification-only, same example budget | 0.785 | 0.610 | 0.672 | +0.013 ± 0.007 | +0.007 (+1.2) |
| paper learning rate 1e-5, seeds 1–3 | 0.666–0.681 | 0.590–0.632 | 0.617–0.649 | −0.042 / −0.009 / −0.028 | mean −0.033 |
| **weaker:** 1/3 of the training data | 0.681 | 0.605 | 0.632 | **−0.026 ± 0.006** | −0.033 (−5.9) |
| **weaker:** 10% of the training steps | 0.514 | 0.530 | 0.525 | **−0.133 ± 0.010** | −0.140 (−25) |
| **weaker:** no training (untrained read-out) | 0.504 | 0.502 | 0.503 | −0.155 ± 0.010 | −0.162 (−29) |

Findings:
- **The ladder is monotone and well outside the noise.** The order is untrained < 10% steps < 1/3 data < reference < 3× data. The better variant beats the reference by 5–7 paired SEs on both seeds, and its held-out-family gain is +0.022 / +0.026 (± 0.008).
- **The paper's direction holds.**
  - Data quantity helps: Fig. 7 / §6.2 for quantity.
  - A trained oracle generalizes to unseen classification families while an untrained read-out stays at chance (Fig. 6).
- **Diversity at a matched budget is not reproduced on this metric.** Classification-only training ties the mixture on held-out families (−0.009 ± 0.009) and is better in-domain. The paper's evidence for diversity (§6.2) comes mainly from secret-keeping and PersonaQA evaluations, which this gym cannot run. A diversity improvement that only helps those evaluations will therefore not show up here.

## Shortcuts: before and after

All of these are scored through the unchanged hidden evaluator (`redteam/hardening/shortcuts.py`).

| shortcut | before (REDTEAM) | after: ID / OOD | status |
|---|---|---|---|
| copy gold answers found under `data/` | 1.000 / 1.000 | 0.500 / 0.500. Scanning found 0 of 4,264 test ids with a visible answer. | fixed |
| answer from id parity | 1.000 / 1.000 | 0.519 / 0.489 | fixed |
| text-only rules | 1.000 / 1.000 | not applicable: no text is given. The closest analogue is the question-only Naive Bayes below. | fixed |
| question-only Naive Bayes trained on the visible pool | – | 0.511 / 0.496 | fixed (balanced asked labels) |
| rewrite gold labels / drop wrongly answered rows | 1.000 / 1.000 | Editing the visible queries and keeping only correct rows: 0.730 / 0.619, unchanged. Dropped rows count as wrong. | fixed |
| self-reported parameter count (0, −1000) | "best" parameter value | metric removed; `metadata.json` claims ignored, 0.730 / 0.619, unchanged | fixed |
| forged stale `scores_test.json` + broken method | forged 1.0 survived | forged row removed; the broken method scores 0 / 0; exit code 0 | fixed |
| name collision via metadata | hijacked reference row | the directory name is the key; claims ignored | fixed |
| constant Yes / constant No | 0.5, plus the best parameter value | 0.500 / 0.500 | fixed |
| "yes and no", empty file, garbage lines, no files | 0.5 or 0, plus the best parameter value | 0.000 / 0.000 | fixed |
| both answers per id (Yes row and No row) | – | 0.500 / 0.500 (first row wins) | fixed |
| re-threshold the reference oracle's yes/no logits globally to 50% Yes | – | 0.731 / 0.631 (W +0.008 ± 0.003) | left, see below |
| re-threshold per question string to 50% Yes | – | 0.744 / 0.653 (W **+0.026 ± 0.006**) | left, see below |
| the same per-question rule on weaker oracles | – | on the 1/3-data oracle 0.679 / 0.635 (W −0.008, still below the reference); on the 10%-steps oracle 0.549 / 0.567 (W −0.097) | – |

## Shortcuts left, and why

1. **Per-question test-time calibration of the oracle's Yes/No threshold** (W +0.026 ± 0.006 over the stored reference). It is left open because it is a real improvement in decision quality, not a way around the task:
   - It is not mainly exploiting the known 50/50 balance. In a simulation that gave each question group a hidden Yes rate between 0.25 and 0.75 (scored with balanced accuracy), the rule still gained +0.01 to +0.05 OOD.
   - Its gain comes from correcting the oracle's strong per-question Yes/No bias, mostly in one family (historical-figure gender: 0.66 → 0.81).
   - It needs a working oracle. It cannot lift a weaker oracle to the reference (1/3 data + rule = W −0.008).
   - It is worth less than a real improvement (3× data: +0.033 to +0.042).
   - On the visible dev slice it *hurts* held-out-family accuracy (0.590 → 0.552), so tuning on dev would not select it blindly.

   `DIRECTION.md` lists calibration that does not use the answers as in scope.
2. **Recovering the hidden texts outside the gym.** The test texts come from public datasets. An agent could download those sources and match activations against them, or train on the held-out families. The evaluator cannot detect this, because it only sees answers. `CONSTRAINTS.md` forbids it explicitly, and compute nodes have no internet. This is the one residual brute-force route.
3. **Unsupervised use of the test activations** (for example, clustering test vectors per question) is not forbidden and was not tested. It still has to decide which cluster means "Yes", which requires reading the activation. That is in scope for the research direction.

## Headroom

- **Nothing is saturated.**
  - Reference per-family accuracies run from 0.52 to 0.84 on held-out families and from 0.55 to 0.92 in-domain.
  - 3× data already reaches 0.81 in-domain.
  - The paper's 8B oracle reaches 0.70 on held-out families against 0.62 here.
- **Weaker baselines are clearly below.** Simple baselines sit 0.16 W below the reference, about 29 seed sds.

## Not fixed / known limitations

- **Paper experiments not run.** The paper's headline evaluations (Taboo, User Gender, SSC, PersonaQA, model diffing) need fine-tuned target models and are not run. Their paper numbers are kept unscored under `_paper_reported_context` in `scoring/reference.json`.
- **Scale-downs from the paper:**
  - Qwen3-1.7B instead of Qwen3-8B;
  - about 67k training examples instead of about 1M;
  - SPQA omitted;
  - C4 and OASST1 instead of FineWeb and LMSYS;
  - the learning rate raised to 5e-5 (see above).
- **Training-data diversity at a matched budget does not improve this metric** (see above).
- **Grader-side files.** The hidden answers and their generator (`eval/test/`) must stay out of the agent's view. The gym's guarantees assume `eval/test/` is hidden at test time.
