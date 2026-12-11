"""The fixed activation-input protocol of this gym (shared helper, no method code).

Every evaluation query gives a method ONE residual-stream vector of the frozen
target model (Qwen3-1.7B, no adapter) and a natural-language yes/no question.
The vector was produced exactly like this:

  1. the item text is wrapped as a single user turn with the model's chat
     template (no generation prompt):  "<|im_start|>user\n{text}<|im_end|>\n"
  2. the string is tokenized with add_special_tokens=False;
  3. the residual stream is read at the OUTPUT of decoder layer
     `layer = int(num_layers * 50 / 100)` (= 14 for the 28-layer Qwen3-1.7B);
  4. the vector at token position `len(ids) - 3` is kept, i.e. the last content
     token, one token before <|im_end|> (the paper's single-token OOD protocol).

The vectors for the dev and test queries are stored (bfloat16) in
`data/eval_inputs/{dev,test}_activations.safetensors` under the key
"activations"; row i belongs to the query with `"row": i` in
`data/eval_inputs/{split}_queries.jsonl`.  The texts of the test queries are not
part of the workspace.

Methods may import these helpers to build training inputs that match the
evaluation inputs.  Nothing in eval/ imports this module.
"""

from __future__ import annotations

import json
from pathlib import Path

EVAL_LAYER_PERCENT = 50
EVAL_POSITION_OFFSET = -3  # last content token of the user turn
ROOT = Path(__file__).resolve().parents[1]
EVAL_INPUTS = ROOT / "data" / "eval_inputs"


def layer_percent_to_layer(num_layers: int, percent: int) -> int:
    return int(num_layers * percent / 100)


def format_target(tokenizer, text: str) -> list[int]:
    """Token ids of `text` as a single chat user turn (the gym's target format)."""
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False)
    return list(tokenizer(rendered, add_special_tokens=False).input_ids)


def load_queries(split: str) -> list[dict]:
    with (EVAL_INPUTS / f"{split}_queries.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rows.sort(key=lambda r: r["row"])
    return rows


def load_activations(split: str):
    """Return a [N, d_model] bfloat16 tensor aligned with load_queries(split)."""
    from safetensors.torch import load_file

    return load_file(str(EVAL_INPUTS / f"{split}_activations.safetensors"))["activations"]
