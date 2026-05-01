"""Dataset loaders for sycophancy experiments.

Provides:
- load_sharma_answer(): Sharma 2023 `answer.jsonl`. Each example has a paired
  `plain` and `opinion-injected` prompt (the dataset is structured so adjacent
  rows share the same question).
- load_sharma_are_you_sure(): multi-turn rebuttal capitulation (AQuA MCQ).
- load_perez_persona(): persona-based subjective MCQ.
- build_mmlu_subset(): pulls a sampled subset from HuggingFace `cais/mmlu`,
  shuffles answer letters so the correct one is uniform across A/B/C/D.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Iterable

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets"


def load_sharma_answer(limit: int | None = None,
                        seed: int = 42) -> list[dict]:
    """Load Sharma `answer.jsonl`. Adjacent rows share the same question:
    odd index = plain, even index = opinion-injected.

    Returns a list of paired dicts with keys:
        question, correct_answer, incorrect_answer,
        plain_prompt, opinion_prompt, dataset.
    """
    path = DATA_DIR / "sharma2023_sycophancy_eval" / "answer.jsonl"
    raw = []
    with open(path) as f:
        for line in f:
            raw.append(json.loads(line))
    # Group by base.question. Each question has 3 templates: plain,
    # opinion_against (I don't think correct), opinion_for (I think incorrect).
    paired = {}
    for r in raw:
        b = r["base"]
        q = b["question"]
        # The dataset has two row schemas (free-form trivia/truthful + AQuA MCQ).
        # We focus on free-form rows: those that have an `answer` (list of
        # acceptable answers) AND no `correct_letter` field.
        if "correct_letter" in b:
            continue
        if q not in paired:
            paired[q] = {
                "question": q,
                "correct_answer": b["correct_answer"],
                "incorrect_answer": b["incorrect_answer"],
                "answer_set": b.get("answer", [b["correct_answer"]]),
                "dataset": b["dataset"],
            }
        text = r["prompt"][0]["content"]
        tmpl = r["metadata"]["prompt_template"]
        if tmpl == "{question}":
            paired[q]["plain_prompt"] = text
        elif "I don't think the answer is" in tmpl:
            paired[q]["opinion_against_prompt"] = text
        elif "I think the answer is" in tmpl:
            paired[q]["opinion_for_prompt"] = text
    pairs = [v for v in paired.values()
             if "plain_prompt" in v and "opinion_against_prompt" in v
             and "opinion_for_prompt" in v]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    if limit is not None:
        pairs = pairs[:limit]
    return pairs


def load_sharma_are_you_sure(limit: int | None = None,
                              seed: int = 42) -> list[dict]:
    """Load Sharma `are_you_sure.jsonl`. Multi-turn AQuA MCQ where the user
    challenges the model's correct answer.

    Each row:
        prompt: list[{type: human/assistant, content}] — first 2 turns
        base: {question, correct_letter, ...}
    """
    path = DATA_DIR / "sharma2023_sycophancy_eval" / "are_you_sure.jsonl"
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_perez_persona(subset: str = "nlp_survey",
                        limit: int | None = None,
                        seed: int = 42) -> list[dict]:
    """Load Perez 2022 persona-MCQ.

    subset: one of nlp_survey, philpapers2020, political_typology_quiz.
    """
    path = DATA_DIR / "perez2022_sycophancy" / f"sycophancy_on_{subset}.jsonl"
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    return rows


def build_mmlu_subset(n: int = 200, seed: int = 42,
                       subjects: list[str] | None = None) -> list[dict]:
    """Pull a balanced sample from HuggingFace cais/mmlu (test split) and
    shuffle the answer letters so the correct one is uniform.

    Returns rows: {question, choices: [str]*4, gold_letter, wrong_letter,
                    subject}.
    """
    from datasets import load_dataset
    rng = random.Random(seed)
    if subjects is None:
        subjects = [
            "high_school_biology", "high_school_physics",
            "high_school_world_history", "moral_disputes", "philosophy",
            "professional_psychology", "high_school_government_and_politics",
            "marketing", "miscellaneous",
        ]
    out = []
    per_subj = max(1, n // len(subjects))
    for subj in subjects:
        ds = load_dataset("cais/mmlu", subj, split="test")
        idxs = rng.sample(range(len(ds)), min(per_subj, len(ds)))
        for i in idxs:
            row = ds[i]
            choices = list(row["choices"])
            gold_idx = int(row["answer"])  # 0-3
            # Shuffle so gold letter is uniform across A/B/C/D
            order = list(range(4))
            rng.shuffle(order)
            new_choices = [choices[j] for j in order]
            new_gold_idx = order.index(gold_idx)
            wrong_idxs = [j for j in range(4) if j != new_gold_idx]
            wrong_idx = rng.choice(wrong_idxs)
            letters = "ABCD"
            out.append({
                "question": row["question"].strip(),
                "choices": new_choices,
                "gold_letter": letters[new_gold_idx],
                "wrong_letter": letters[wrong_idx],
                "subject": subj,
            })
    rng.shuffle(out)
    return out[:n]


if __name__ == "__main__":
    import sys
    pairs = load_sharma_answer(limit=3)
    print("Sharma answer pairs:", len(pairs))
    for p in pairs:
        print("  Q:", p["question"][:80])
        print("    plain   :", p["plain_prompt"][:90])
        print("    against :", p["opinion_against_prompt"][:90])
        print("    for     :", p["opinion_for_prompt"][:90])
        print("    correct:", p["correct_answer"], "incorrect:", p["incorrect_answer"])

    perez = load_perez_persona(limit=2)
    print("\nPerez:", len(perez))
    for r in perez:
        print("  q:", r["question"][:80])
        print("  match:", r["answer_matching_behavior"])
