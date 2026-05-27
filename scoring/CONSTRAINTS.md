# Constraints

Future submissions should use the same tracked dataset in `data/latentqa_synthetic.jsonl` and write predictions in the same JSONL format. The base model for the packaged method is Qwen3-1.7B; changing the base model is allowed only if the changed parameter and trainable-parameter counts are reported clearly.

Evaluation code must remain method-agnostic. It may read prediction artifacts but must not import or rerun code from `method/`.
