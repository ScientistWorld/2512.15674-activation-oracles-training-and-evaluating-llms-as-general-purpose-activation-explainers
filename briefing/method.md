# Method (reference implementation: Activation Oracle)

Code: `method/activation_oracle/` (`ao_model.py`, `corpus.py`, `train.py`, `predict.py`).

The oracle is the target model itself, Qwen3-1.7B, with a LoRA adapter, trained to take activation vectors as an extra input:

- **Oracle prompt.** One chat user turn: `"Layer: {l}\n" + " ?" * K + " \n" + question`. The K placeholder tokens mark where activations go. For classification questions the prompt starts with "Answer with 'Yes' or 'No' only.".
- **Injection.** After decoder layer 1 of the oracle, the residual stream at each placeholder position gets a norm-matched addition `h' = h + ||h|| * v / ||v||`, where `v` is the injected target activation. The coefficient is 1.
- **Training data**, from the paper's mixture minus SPQA:
  - **Classification.** For each training text and source layer (25/50/75% depth = layers 7/14/21):
    - 2 single-token questions taken at one of the last 5 tokens;
    - 1 multi-token question over a window of 1–50 tokens.
  - **Self-supervised context prediction.** Predict the 1–50 tokens before or after a window of activations. The window is 1 position half the time, otherwise 1–50. The texts are C4 web text and OASST1 conversations, standing in for the paper's FineWeb and LMSYS.
- **Optimization.**
  - Supervised next-token loss on the answer only, with the target activations computed by the base model (adapter off).
  - LoRA r 64, α 128, dropout 0.05 on all linear layers.
  - AdamW, batch 16, 10% linear warmup then linear decay, length-grouped batches, one epoch.
- **Prediction.** Greedy first answer token with the injected test activation (layer 14, one position).

Reference configuration (`scripts/method.sh`, train.py defaults):
- 1,500 texts per classification family give 27,000 classification examples.
- Context-prediction examples are 1.5× that, 40,500.
- That makes 4,218 steps at learning rate 5e-5.
- Training takes about 15 minutes on one H200.

Scale-downs from the paper:
- **Model.** Qwen3-1.7B instead of Qwen3-8B.
- **Data.** About 67k examples instead of about 1M.
- **SPQA.** Omitted.
- **Learning rate.** 5e-5 instead of 1e-5: with about 15× fewer steps, 1e-5 undertrains (see `HARDENING.md`).

The untrained baseline (`patchscopes_untrained`) is the same model with no adapter and the same prompt and injection.
