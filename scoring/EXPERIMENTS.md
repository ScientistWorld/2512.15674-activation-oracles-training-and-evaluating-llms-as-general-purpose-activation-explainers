# Experiments

The paper's exact reported reference values are kept in `scoring/reference.json`. The experiments below are the reproducible scaled gym currently implemented in this workspace: they test whether hidden-state information supports yes/no question answering on a compact tracked dataset so future agents can iterate without needing the paper's full model and dataset budget.

## in_domain_binary_classification

This experiment tests whether a method can use target-model activations to answer yes/no questions on held-out examples from task families that were represented during training. The dataset is balanced, so always answering one label scores chance accuracy. A successful method should exceed chance while keeping the reported trainable-parameter budget fixed.

## out_of_domain_binary_classification

This experiment tests the harder generalization setting: yes/no questions from task families not included in training. It is a lightweight version of the paper's held-out classification evaluation. This score is tracked separately so progress on the minimum activation-decoding claim is not confused with stronger out-of-domain transfer.
