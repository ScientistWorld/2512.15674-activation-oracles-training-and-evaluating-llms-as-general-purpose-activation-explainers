# Overview

Paper: *Activation Oracles* (arXiv 2512.15674). Language models are trained to accept another model's hidden activations as an input and to answer natural-language questions about them. The paper shows that training on a diverse mixture of activation-verbalization tasks lets such oracles generalize to held-out questions, including held-out classification datasets on which untrained read-outs are at chance.

This gym reproduces the held-out classification result at reduced scale. The target model is Qwen3-1.7B and the input is one layer-14 activation per item. A method sees only the activation and a yes/no question, never the text. It is scored on new texts from six training families and on seven question families never seen in training. See `problem.md`, `evaluation.md` and `scoring/TARGETS.md`.
