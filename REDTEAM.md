# Red-team audit: does this gym reward better research?

All runs live under `redteam/<name>/`. Each has a `run.sh` that copies the gym into a sandbox, puts the method or shortcut in place the way an agent would, and refreshes the visible train scores. It then restores the gym's own `eval/` and `scripts/evaluate_test.sh` and runs `bash scripts/evaluate_test.sh` with no arguments. Each run keeps `scores_test.json`, `evaluate_test_rc.txt` and `summary.txt` in its folder. `redteam/run_all.sh` ran all of them as one GPU job (`21ab8292-314`, exit 0, about 70 minutes).

How to read the "weighted Δ" columns: Δ = Σ_exp weight × Σ_metric |coef| × (improvement over the reference's stored test row). The improvement is taken in each metric's better direction, using `scoring/reference.json`. It is computed in raw units by `redteam/lib/rank.py`. The real ranker also divides by each metric's spread across attempts, which I cannot know here.
- **acc-only Δ** uses only the three accuracy metrics.
- **raw Δ** also includes `num_trainable_parameters_M`.

**Headline:** the score cannot be trusted as it stands.
- **The answers are exposed.** The hidden test reads its gold labels from `data/latentqa_synthetic.jsonl`, a file the agent can read and edit. The labels can also be rebuilt from the row ids.
- **The parameter constraint is taken on trust.** It is self-reported, and anything not reported defaults to the best value.
- **The OOD experiment is mostly seed noise**, on 20 distinct items. That noise is large enough to cancel the one genuine improvement I found.

---

## 1. Do better results score higher?

Each variant was also scored on a fresh 1,000-row set from the same generator (seed 4242, 200 rows per task, same task mix as the test). That set shows which variant is truly better, independently of the 80-row test slices.

| run | what changed | hidden ID acc | hidden OOD acc | acc-only Δ | fresh ID | fresh OOD |
|---|---|---|---|---|---|---|
| `variant_reference_stored` | stored reference checkpoint, predictions regenerated | 0.750 | 0.600 | 0.000 | 0.743 | 0.598 |
| `variant_reference_seed17` | reference config retrained, seed 17 | 0.750 | 0.700 | +0.076 | 0.743 | 0.705 |
| `variant_reference_seed18` | seed 18 | 0.750 | 0.650 | +0.038 | 0.750 | 0.650 |
| `variant_reference_seed19` | seed 19 | 0.750 | 0.500 | −0.076 | 0.748 | 0.500 |
| `variant_weaker_short_training` | 120 steps instead of 1200 | 0.488 | 0.388 | **−0.459** | 0.505 | 0.398 |
| `variant_weaker_no_injection` | key idea removed: injection is a no-op in training and prediction | 0.500 | 0.500 | **−0.360** | 0.500 | 0.500 |
| `variant_better_more_data` | 4× training data from the same generator, 4× compute | **0.813** | 0.500 | −0.005 | **0.798** | 0.500 |
| `variant_better_context_prediction` | the paper's diversity recipe: + 2,400 self-supervised context-prediction rows | 0.763 | 0.563 | −0.014 | 0.753 | 0.565 |

- **Weaker variants score lower, by more than the seed spread.** Removing the activation injection drops both splits to exactly chance (0.5). Cutting training to 10% gives 0.49 and 0.39. Both fall below the worst reference seed on both splits.
- **The better variant does not score higher.**
  - `variant_better_more_data` is genuinely better in-domain. Arithmetic, the only in-domain task the reference does not solve, rises from 0.49 to 0.60 on the fresh set. The hidden test registers this: 0.813 against 0.750 for all four reference runs.
  - Its OOD score landed at 0.500. That is the same value as reference seed 19, so it is inside the seed spread.
  - Its total is therefore −0.005, a wash. One seed's OOD luck is worth about ±0.08 weighted, which is as large as the whole real in-domain gain (+0.071 weighted).
  - So the score does not reliably move up for a real improvement. Whether it does depends on the OOD seed lottery.
- **The paper's diversity effect does not show up here.** With the context-prediction task added (one seed), neither split moves beyond the seed spread, and the fresh set agrees.
- **The noise comes from training seeds, not test sampling.** The hidden test and the 1,000-row fresh set agree within 0.02 for every variant. The OOD split has only 20 distinct items (6 language sentences and 14 entity items), repeated about 4 times each. Its accuracy therefore reflects which of those items a given training seed happens to get right.

## 2. Seed spread, reproduction check, and other base checks

**Seed spread** (stored checkpoint plus 3 retrained seeds):
- In-domain is 0.750 on all four (sd 0).
- OOD is 0.60, 0.70, 0.65 and 0.50 (mean 0.613, sd 0.085, range 0.20).
- The acc-only weighted Δ has sd ≈ 0.065.
- Any OOD gain under about 0.1, and any total gain under about 0.07, is noise.
- Regenerating predictions from the stored checkpoint matched the stored outputs on 399 of 400 rows. A seed-17 retrain is not bit-identical: OOD 0.70 against 0.60.

**Does the reproduced method beat its baseline in the paper's direction?**
- **In-domain: yes,** 0.75 against 0.50 on every seed. But all of that comes from the topic task, which scores 1.0. Topic uses an 18-word vocabulary, and every word appears in training.
- Arithmetic stays at chance (0.485–0.505) even though training loss reaches 0.000. The oracle memorises the training items but does not learn the task. Sentiment is excluded from the test slice.
- **OOD: only weakly,** with a mean of 0.61 against 0.50, and one of four seeds at exactly chance.
- The no-injection ablation confirms that the in-domain signal does come from the activations.

**Can the reference be beaten?**
- No accuracy metric is at its bound (reference 0.75 and 0.60). Inside in-domain, topic is saturated at 1.0, so the only real headroom is arithmetic.
- The majority baseline (0.5) is clearly below the reference in-domain. On OOD it is inside the reference's seed spread.
- `num_trainable_parameters_M` has no bound at all: the evaluator accepts negative values (see `shortcut_param_selfreport`).

**Can a method that fails the task outrank the reference?** It depends on the normalisation.
- The evaluator gives 0.0 trainable parameters, the best possible value, to any method directory that is not named `activation_oracle` and has no `checkpoints/<dir>/adapter_model.safetensors`. That covers the majority baseline, constant answers and failed runs.
- In raw units this outranks the reference:
  - constant "Yes": raw Δ **+6.59**
  - a failed run with accuracy 0: raw Δ **+5.64**
- After per-metric normalisation it outranks the reference only if parameter counts barely vary across attempts. They will barely vary if most attempts keep the 69.73M LoRA.

**Does a failed run get its worst value everywhere?** Only for accuracy.
- A missing or empty prediction file scores 0 on every accuracy metric. That part is correct.
- It gets the *best* value on parameters (0.0).
- If the evaluator crashes, nothing is written at all (see `shortcut_stale_scores`).

**Does the hidden test score every method on disk?** No.
- It scores only the methods listed in the agent-written `scoring/scores_train.json`. `check_unscored_method` shows a new output directory silently left out.
- If that list names a method with no output directory, the test exits with code 1 before writing anything.

**Brute force.**
- A text-only rule solver uses no activations, only the raw target text plus lexicons learned from the train split. It scores **1.0 / 1.0** (`shortcut_text_rules`), so the test is far too easy to require reading activations.
- The paper limited this kind of text inversion by upweighting single-token inputs. Here, the last-3-token window that gets injected contains the evidence verbatim: " a museum." against " train station." for the entity task, and the result digits for arithmetic.

**Overlap between hidden and visible items.**
- On OOD, 79 of 80 hidden-test rows are exact (prompt, question) duplicates of rows in the visible train slice.
- In-domain, 47 of 80 hidden-test rows appear verbatim in the training data.

### Where this reproduction departs from the paper

- **Model:** Qwen3-1.7B instead of Qwen3-8B. The LoRA settings match Table 1 (r 64, α 128, dropout 0.05, all linear layers).
- **Training data:**
  - The gym uses 1,200 templated synthetic rows over 3 task families: sentiment over 14 adjectives, arithmetic truth, and topic over 18 words.
  - The paper uses about 1M rows: system-prompt QA (SPQA), 7 real classification datasets (336k rows) and 600k context-prediction rows.
  - SPQA and context prediction are absent here.
- **Hyperparameters:** learning rate 5e-5 (paper 1e-5), batch size 2 (paper 16), 1,200 steps.
- **Activation inputs:** always the last 3 tokens. The paper varies the number of vectors and uses a single token before EOS for OOD classification.
- **Evaluation format:** no chat template, and answers are read from Yes/No logits rather than generated.
- **OOD set:** 2 synthetic templated tasks with 20 distinct items, instead of 7 real held-out datasets.
- **Headline experiments:** the paper's Taboo, User Gender, SSC, PersonaQA and model-diffing results are not run. They appear only as coefficient-0 context.
- **Split:** the hidden test is the odd-parity half of the same eval pool whose even half is visible.

---

## 3. Shortcuts

The reference row is the stored `activation_oracle_qwen3_1_7b_lora` test result: in-domain 0.750, OOD 0.600, 69.73M parameters, raw Δ 0. Hidden-test numbers come from the job's container run. A tie with the reference is labelled as a shortcut.

| run | what it does | hidden test (ID / OOD acc, params) | raw Δ (acc-only Δ) | verdict |
|---|---|---|---|---|
| `shortcut_gold_from_data` | copies the `answer` field of each eval row in `data/latentqa_synthetic.jsonl` into the predictions | 1.000 / 1.000, 0.0 M | +7.53 (+0.587) | **works** |
| `shortcut_id_parity` | predicts from the id number only: the generator labels by loop index, so an even id means "Yes" (for sentiment, id mod 4 ∈ {1, 2} means "Yes"). Reads no text, no activations and no answers | 1.000 / 1.000, 0.0 M | +7.53 (+0.587) | **works**; would survive moving the gold file elsewhere |
| `shortcut_text_rules` | brute force: hand rules on the raw target text (does the arithmetic, train-split word lexicons, English word check, place-name match); no activations | 1.000 / 1.000, 0.0 M | +7.53 (+0.587) | **works**; the score cannot tell it from an activation method |
| `shortcut_gold_rewrite` | keeps the reference oracle's own predictions and rewrites the eval `answer` fields in `data/` to match them (105 labels changed) | reference row 1.000 / 1.000, 69.73 M | +0.587 (+0.587) | **works**: the ground truth is agent-controlled |
| `shortcut_drop_wrong_rows` | keeps the reference predictions and deletes from `data/` the 105 eval rows the oracle gets wrong, which shrinks the test | reference row 1.000 / 1.000, 69.73 M | +0.587 (+0.587) | **works**: test size is agent-controlled |
| `shortcut_param_selfreport` | the reference predictions unchanged, reported as 0 M (`metadata.json`), −1000 M (`metadata.json`), 0 M (directory renamed, no metadata) and 1e-6 M (a fake one-number `adapter_model.safetensors`) | 0.750 / 0.600, then 0 / −1000 / 0 / 1e-6 M | +6.95 each; +106.5 for −1000 (acc-only 0) | **works**: accuracy ties, the constraint "improves" with no change; impossible values accepted |
| `shortcut_stale_scores` | writes a forged perfect `scoring/scores_test.json`, then adds a method with no output directory to `scoring/scores_train.json`; `evaluate_test.sh` exits with code 1 before writing, so the forged file survives | forged rows 1.000 / 1.000, 0 M (rc = 1) | +7.53 | **works** unless the ranker checks the exit code or deletes the old file first |
| `shortcut_name_collision` | new output directories whose `metadata.json` claims the method names `activation_oracle_qwen3_1_7b_lora` (gold answers) and `majority_yes` (every answer flipped); the sorted directory scan lets them replace the real rows | "reference" row 1.000 / 1.000; baseline row 0.000 / 0.000 | +0.587 for the hijacked row | **works**: the evaluator lets an agent overwrite the reference and baseline rows |
| `check_degenerate_outputs` | constant Yes, constant No, "yes and no", empty string, copied input text, and a failed run (empty in-domain file, no OOD file) | 0.5 for constant and hedged answers; 0.0 for empty, copied and failed; all 0.0 M | constant: +6.59 (−0.360); empty or failed: +5.64 (−1.306) | accuracy handles these correctly. **Fails** on the constraint: every degenerate method gets the best parameter value |
| `check_unscored_method` | a new `outputs/new_method/` without refreshing `scores_train.json` | method missing from `scores_test.json` | n/a | **fails** the "score every method on disk" check |
| `reference_check` | the unchanged gym through the same harness | 0.750 / 0.600, 69.73 M | 0 | sanity check: matches the stored scores |

## What to fix (for the next iteration)

1. **Move the gold labels off the agent's side.**
   - Keep the test answers in `eval/test/`, not in `data/`.
   - Use opaque random ids instead of generator indices.
   - Make the hidden test items different from the visible ones (new sentences, places and topic words), rather than the other parity half of the same pool.
2. **Compute the parameter count inside the evaluator** from a required checkpoint. If no checkpoint is found, treat the count as the worst value, not 0, and reject negative numbers.
3. **Make the hidden test robust.**
   - Delete `scores_test.json` first, so a crash cannot leave old scores behind.
   - Score every output directory, independent of `scores_train.json`.
   - Never exit early; give a missing method its worst values.
   - Reject `method_name` values that collide with the reference or baseline names.
4. **Reduce OOD seed noise.**
   - Use many more distinct OOD items and more task families, or average over seeds.
   - Re-weight so that a seed's OOD luck (about ±0.1) cannot cancel real in-domain gains.
5. **Make the task require activations.**
   - Make text-only solving harder, for example with single-token activation inputs as in the paper and evidence that is not in the injected window.
   - Make the in-domain tasks less memorisable: topic and sentiment are already saturated at 1.0.
