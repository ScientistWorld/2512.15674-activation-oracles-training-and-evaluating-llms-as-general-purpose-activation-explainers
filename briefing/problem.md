# Problem

Read a language model's hidden state and answer a yes/no question about the text that produced it.

A fixed target model, Qwen3-1.7B, has read a short text (a movie-review phrase, a factual statement, a headline, a sentence in some language, ...). You do **not** get the text. You get one residual-stream vector, 2048 numbers, together with a natural-language question about the text, such as "Is this headline about China?" or "Is the primary language of this text Thai?". Your system must answer "Yes" or "No".

Input protocol (fixed for every method; helpers in `data/activation_protocol.py`):
- The text is formatted as one user turn with the target model's chat template (`enable_thinking=False`) and tokenized.
- The vector is the output of decoder layer 14 (50% depth, 0-based) at the last content token of the user turn (token index `len(ids) - 3`).
- Each input is a single vector at a single position.

Two settings are scored:
1. **In-domain held-out items.** New texts from six question families for which labelled training texts are provided: sentiment, statement truth (two sources), speaker gender, named-entity mention and tense.
2. **Held-out families.** Seven question families that have no training data at all: news topic, language identification, singular/plural subject, three headline-subject families and historical-figure gender. They test whether the ability to verbalize activations transfers to questions of a new kind.

What you have:
- **Training texts.** `data/train_pool/<family>.jsonl` holds labelled texts with example questions and answers for the six in-domain families. The question paraphrases are in `data/paraphrases.json`.
- **The target model.** `data/downloads/Qwen3-1.7B` is used to compute activations for any text you like.
- **Unlabelled corpora.** Web text and chat conversations in `data/downloads/context_corpus/`.
- **Visible dev slice.**
  - Queries are in `data/eval_inputs/dev_queries.jsonl`, the activations in `dev_activations.safetensors`, and the answers in `eval/train/dev_items.jsonl`.
  - It covers the six in-domain families plus six further held-out families, which are different from the hidden test's held-out families.
- **Hidden-test inputs.** Queries are in `data/eval_inputs/test_queries.jsonl` and activations in `test_activations.safetensors`. The answers are not in the workspace.

A method writes `outputs/<method>/predictions_dev.jsonl` and `outputs/<method>/predictions_test.jsonl`. Each line is `{"id": ..., "prediction": "Yes" | "No"}`.
