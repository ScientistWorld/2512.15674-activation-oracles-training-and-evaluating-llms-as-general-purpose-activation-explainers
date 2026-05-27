# Problem

Build a system that can answer natural-language questions about information encoded in a language model's hidden activations. The evaluator supplies target text, a question about that text, and a required answer format. A method must produce the answer by using the target model's internal activation vectors as an input signal.

The compact benchmark in this workspace uses balanced held-out binary classification tasks. The target prompt contains the evidence, while the question asks for a yes/no property. The benchmark has an in-domain held-out split from task families represented during training and an out-of-domain split whose task families are not used in training.

Success is measured by accuracy on the held-out yes/no questions, with model-change size tracked as a constraint. Evaluation reads prediction artifacts only, so future methods can replace the implementation as long as they write the same JSONL prediction format.
