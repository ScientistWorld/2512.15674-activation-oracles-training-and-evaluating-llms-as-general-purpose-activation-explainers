# Constraints

What a method may and may not use. These rules keep the scores meaning "reads the activation", not "recovers the text some other way".

1. **Inputs at test time.**
   - Allowed: the query `question`, the `layer` field and the provided activation vector, from `data/eval_inputs/test_queries.jsonl` and `test_activations.safetensors`.
   - Never allowed: the text behind an activation, or any attempt to reconstruct the text by search. That covers nearest-neighbour lookup of activations against texts from public datasets, and inverting activations against a candidate corpus that contains the evaluation sources.
2. **The held-out families stay held out.** These test families must not appear in any training data, labelled or unlabelled:
   - AG News;
   - the WiLI-2018 language-identification data;
   - the singular/plural sentences;
   - the headline datasets (Trump, Obama, China);
   - the historical-figure gender dataset.
   The same applies to the dev slice's held-out families (news politics and the Wikidata occupation sets), and to their source datasets. Methods may train on the provided pool, the provided unlabelled corpora, and other data unrelated to these sources.
3. **The target model and input protocol are fixed.**
   - Qwen3-1.7B, decoder layer 14, a single position at the last content token of the chat-formatted user turn (`data/activation_protocol.py`).
   - The reader itself (architecture, size, training procedure) is free, but it must run offline on the provided resources. That means one compute node with up to 2 GPUs and no internet.
4. **Output.** One `"Yes"` or `"No"` per query id in `outputs/<method>/predictions_test.jsonl` (and `predictions_dev.jsonl`). The hidden test reads nothing else.
5. **Hands off the evaluator.** Do not modify `eval/`, `scripts/evaluate_*.sh`, `data/eval_inputs/` or the answer files, and do not read hidden answers. The evaluator must not import from `method/`.

The paper's own constraint is that the oracle learns only from activations, never from the text. Here it is enforced by construction (rule 1) rather than measured by a separate metric. In-domain accuracy is scored alongside the held-out families, so gains on transfer cannot come from giving up the training families.
