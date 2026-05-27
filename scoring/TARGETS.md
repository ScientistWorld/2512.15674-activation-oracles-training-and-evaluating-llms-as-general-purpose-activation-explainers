# Targets

## heldout_binary_classification

Primary target: maximize `accuracy` on held-out binary classification tasks from activation-conditioned answers.

Constraint target: keep `num_trainable_parameters_M` fixed or lower. A future method should not improve by switching to a larger trainable adapter or full fine-tuning unless it reports that changed constraint.
