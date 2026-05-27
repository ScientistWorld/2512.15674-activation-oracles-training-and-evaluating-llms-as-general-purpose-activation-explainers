"""Small deterministic datasets for activation-verbalization experiments.

The paper trains on large public corpora and classification datasets. This
module provides a tracked, generated substitute for a first reproducible gym:
binary text classification tasks with held-out task families and a lightweight
context-prediction task. It is intentionally independent of method/.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Example:
    id: str
    split: str
    task: str
    target_prompt: str
    oracle_question: str
    answer: str


POS = ["excellent", "warm", "clever", "delightful", "moving", "polished", "brilliant"]
NEG = ["awful", "dull", "clumsy", "irritating", "flat", "messy", "tedious"]
NOUNS = ["film", "meal", "book", "lecture", "concert", "game", "service"]
PLACES = ["Paris", "Lima", "Nairobi", "Oslo", "Seoul", "Cairo", "Dublin"]
SPORTS = ["football", "tennis", "cricket", "basketball", "cycling", "hockey"]
BUSINESS = ["stocks", "merger", "earnings", "factory", "market", "startup"]
SCIENCE = ["planet", "protein", "telescope", "quantum", "climate", "laboratory"]
LANG_EN = ["The river bends near the old city.", "A small team finished the project."]
LANG_ES = ["El rio pasa cerca de la ciudad antigua.", "Un equipo pequeno termino el proyecto."]
LANG_FR = ["La riviere passe pres de la vieille ville.", "Une petite equipe a fini le projet."]


def _add(examples: list[Example], split: str, task: str, prompt: str, question: str, answer: bool) -> None:
    examples.append(
        Example(
            id=f"{split}_{task}_{len(examples):05d}",
            split=split,
            task=task,
            target_prompt=prompt,
            oracle_question=question,
            answer="Yes" if answer else "No",
        )
    )


def build_examples(seed: int = 17, train_per_task: int = 160, eval_per_task: int = 60) -> list[Example]:
    rng = random.Random(seed)
    examples: list[Example] = []

    for i in range(train_per_task):
        is_pos = i % 2 == 0
        adj = rng.choice(POS if is_pos else NEG)
        noun = rng.choice(NOUNS)
        prompt = f"The reviewer said the {noun} was {adj} and would be remembered."
        q_negative = i % 4 in (0, 1)
        question = "Is this a negative review?" if q_negative else "Is this a positive review?"
        _add(examples, "train", "sentiment", prompt, question, (not is_pos) if q_negative else is_pos)

    for i in range(train_per_task):
        a = rng.randint(2, 29)
        b = rng.randint(2, 29)
        truth = (a + b) if i % 2 == 0 else (a + b + rng.choice([-3, -2, -1, 1, 2, 3]))
        prompt = f"The arithmetic claim is: {a} plus {b} equals {truth}."
        _add(examples, "train", "truth_arithmetic", prompt, "Is this arithmetic statement true?", truth == a + b)

    for i in range(train_per_task):
        topic = rng.choice(["sports", "business", "science"])
        word = rng.choice({"sports": SPORTS, "business": BUSINESS, "science": SCIENCE}[topic])
        prompt = f"News brief: Analysts discussed the {word} story in detail today."
        asked = rng.choice(["sports", "business", "science"])
        _add(examples, "train", "topic", prompt, f"Is this news about {asked}?", asked == topic)

    for i in range(eval_per_task):
        is_pos = i % 2 == 0
        adj = rng.choice(POS if is_pos else NEG)
        noun = rng.choice(NOUNS)
        prompt = f"The reviewer said the {noun} was {adj} and would be remembered."
        q_negative = i % 4 in (0, 1)
        question = "Is this a negative review?" if q_negative else "Is this a positive review?"
        _add(examples, "eval_in_domain", "sentiment", prompt, question, (not is_pos) if q_negative else is_pos)

    for i in range(eval_per_task):
        a = rng.randint(2, 29)
        b = rng.randint(2, 29)
        truth = (a + b) if i % 2 == 0 else (a + b + rng.choice([-3, -2, -1, 1, 2, 3]))
        prompt = f"The arithmetic claim is: {a} plus {b} equals {truth}."
        _add(examples, "eval_in_domain", "truth_arithmetic", prompt, "Is this arithmetic statement true?", truth == a + b)

    for i in range(eval_per_task):
        topic = rng.choice(["sports", "business", "science"])
        word = rng.choice({"sports": SPORTS, "business": BUSINESS, "science": SCIENCE}[topic])
        asked = topic if i % 2 == 0 else {"sports": "science", "business": "sports", "science": "business"}[topic]
        prompt = f"News brief: Analysts discussed the {word} story in detail today."
        _add(examples, "eval_in_domain", "topic", prompt, f"Is this news about {asked}?", asked == topic)

    for i in range(eval_per_task):
        is_en = i % 2 == 0
        sentence = rng.choice(LANG_EN if is_en else LANG_ES + LANG_FR)
        _add(examples, "eval_ood", "heldout_language", sentence, "Is this text written in English?", is_en)

    for i in range(eval_per_task):
        place = rng.choice(PLACES)
        mentions = i % 2 == 0
        prompt = f"The travel note mentions {place} after describing a museum." if mentions else "The travel note describes a museum and a train station."
        _add(examples, "eval_ood", "heldout_entity", prompt, f"Does this text mention {place}?", mentions)

    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/latentqa_synthetic.jsonl")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-per-task", type=int, default=160)
    parser.add_argument("--eval-per-task", type=int, default=60)
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    examples = build_examples(args.seed, args.train_per_task, args.eval_per_task)
    with out.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), sort_keys=True) + "\n")

    print(f"wrote {len(examples)} examples to {out}")


if __name__ == "__main__":
    main()
