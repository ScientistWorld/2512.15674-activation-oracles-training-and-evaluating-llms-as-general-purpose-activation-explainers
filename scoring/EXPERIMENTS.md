# Experiments

## heldout_binary_classification

This experiment tests whether a method can use target-model activations to answer yes/no questions from task families that were not included in training. It is intended as a lightweight version of the paper's held-out classification evaluation: the baseline is balanced chance-level behavior, and a successful method should score above chance without increasing the trainable parameter budget.
