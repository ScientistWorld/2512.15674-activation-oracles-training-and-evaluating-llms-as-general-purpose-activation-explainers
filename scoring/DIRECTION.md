# Direction

Stay in activation verbalization: systems that read a model's hidden states and answer natural-language questions about them, and that generalize to questions they were not trained on.

In scope:
- **Training data.** Its quantity, diversity and mixture: new self-supervised or synthetic verbalization tasks, and more or better classification data from the allowed sources.
- **The read-out interface.** How activations enter the reader (injection site and rule, number of positions, layers), and which model serves as the reader.
- **Training.** Optimization and schedule.
- **Decision rules.** How the reader turns its output into an answer, for example calibration that does not use hidden answers.

Out of scope:
- Solving the questions from text.
- Recovering the hidden text by matching activations against the evaluation sources.
- Training on the held-out families' datasets (see `CONSTRAINTS.md`).
