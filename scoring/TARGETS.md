# Targets

`scoring/reference.json` records paper-reported numbers for the main secret-keeping and model-diffing claims where exact values are stated in the paper text, including Taboo, User Gender, Secret Side Constraint, and emergent-misalignment model diffing. The current runnable gym scores a scaled binary-classification reproduction in `scoring/scores.json`; these experiments are not claimed to be paper-reported tables.

## in_domain_binary_classification

Primary target: maximize `accuracy` on held-out in-domain binary classification tasks from activation-conditioned answers.

Constraint target: keep `num_trainable_parameters_M` fixed or lower. A future method should not improve by switching to a larger trainable adapter or full fine-tuning unless it reports that changed constraint.

## out_of_domain_binary_classification

Primary target: maximize `accuracy` on held-out out-of-domain binary classification tasks from activation-conditioned answers.

Constraint target: keep `num_trainable_parameters_M` fixed or lower. This target is secondary to the in-domain minimum but captures the stronger generalization direction emphasized by the paper.
