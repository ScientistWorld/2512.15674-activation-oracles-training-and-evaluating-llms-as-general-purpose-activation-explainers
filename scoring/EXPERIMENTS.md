# Experiments

Both experiments ask whether a system can recover a property of a text from a single hidden-state vector of a fixed target model (Qwen3-1.7B, layer 14) when it is given a yes/no question about that property. The system never sees the text. Answers are balanced, so a constant answer or a guess from the question wording scores 0.5. Accuracy above 0.5 shows that the answer was read out of the activation.

## in_domain_heldout_classification

New texts from the six question families that have labelled training data: sentiment, statement truth (two sources), speaker gender, named-entity mention and tense. This checks that the system has learned to read these properties out of activations, on texts it was not trained on. In the paper, this is the training-distribution side of the classification tasks.

## ood_heldout_classification

Seven question families with no training data at all:
- news topic;
- language identification;
- singular/plural subject;
- three "is this headline about X" families;
- "is this historical figure male".

It tests the paper's central claim: an activation reader trained on a diverse set of tasks generalizes to questions of a new kind, while an untrained read-out stays near chance. This is the paper's held-out classification evaluation (Figure 6, right) at reduced scale. The visible dev slice uses six different held-out families, so tuning on dev does not fit the test families.
