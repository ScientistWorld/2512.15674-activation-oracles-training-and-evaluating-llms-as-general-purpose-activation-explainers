# data/

Problem assets shared by every method. Nothing here depends on `method/`.

| path | what | tracked |
|---|---|---|
| `train_pool/<family>.jsonl` | Labelled training texts for the six in-domain families (sst2, geometry_of_truth, relations, md_gender, ner, tense). Up to 6,000 texts per family. Each row is `{id, family, text, label, qas: [3 × {question, answer}]}`. | yes |
| `paraphrases.json` | Question paraphrase templates for the in-domain families (the paper's templates). | yes |
| `eval_inputs/{dev,test}_queries.jsonl` | Evaluation queries `{id, row, layer, question}`. `row` indexes the activation tensor. | yes |
| `eval_inputs/{dev,test}_activations.safetensors` | Key `activations`, bf16 `[N, 2048]`: Qwen3-1.7B decoder-layer-14 output at the last content token of the chat-formatted text. | yes (4.6 MB + 17 MB) |
| `activation_protocol.py` | Helpers that reproduce the input protocol (chat formatting, layer, position) and load the queries and activations. | yes |
| `downloads/Qwen3-1.7B/` | Target model (also usable as the reader's base model). | no; `scripts/download.sh` |
| `downloads/context_corpus/` | Unlabelled text: a C4 English validation shard and OASST1 conversation trees. | no; `scripts/download.sh` |

Provenance:
- **Pools, paraphrases and queries.** Built once from public sources: the paper's code release (pinned commit), GLUE SST-2, MD-Gender and a 22-language WiLI-2018 subset.
- **Splits.**
  - Evaluation texts are grouped by near-duplicate key before splitting, and no evaluation text appears in the pools.
  - SST-2 evaluation items come only from the GLUE dev split.
  - The held-out test families have no visible texts at all.
- **Activations.** Computed on a GPU with the fixed target model.

The answers for the dev slice are in `eval/train/dev_items.jsonl`. The hidden test answers are not in `data/`.

Do not train on the held-out families' source datasets (see `scoring/CONSTRAINTS.md`).
