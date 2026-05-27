# Method

The paper proposes Activation Oracles: language models trained to verbalize information in LLM activations.

For each training example, the target prompt is run through the base model and residual-stream activations are collected from a source layer. The oracle prompt contains a layer identifier, one or more placeholder tokens, and a natural-language question. After transformer layer 1 of the oracle model, each placeholder residual vector is edited with the paper's additive norm-matched steering rule:

```text
h' = h + ||h|| * v / ||v||
```

where `v` is the injected target activation. The oracle is then trained with supervised next-token loss on the natural-language answer. The paper trains LoRA adapters on all linear layers and collects source activations from 25%, 50%, and 75% model depth during training; evaluation commonly uses the 50% layer.

This workspace implements that computation with Qwen3-1.7B as a scale-down from the paper's Qwen3-8B experiments. The scale-down changes model size and dataset size, but preserves the activation collection, norm-matched additive injection, layer-1 hook, LoRA fine-tuning, and held-out classification evaluation protocol.
