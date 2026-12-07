"""Compare rubric scoring with DeBERTa NLI versus a no-model lexical baseline.

This evaluates the supplied validation transcripts directly, so it isolates
grading behavior from OCR. The strict lexical baseline awards a rubric point
only when all meaningful words from one slash-separated rubric alternative
appear in the answer. It intentionally has no semantic model or trained data.

Run from the project root:
    .venv312/bin/python scripts/compare_pretrained_vs_baseline.py
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_dataset  # noqa: E402
from src.evaluator import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, evaluate_answer, load_nli_model  # noqa: E402


STOPWORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "or", "the", "to", "with"}


def lexical_score(answer: str, rubric_points: list[dict[str, Any]]) -> float:
    answer_words = set(re.findall(r"[a-z0-9]+", answer.lower()))
    score = 0.0
    for point in rubric_points:
        alternatives = str(point["concept_or_expected_point"]).split("/")
        matched = False
        for alternative in alternatives:
            words = {
                word for word in re.findall(r"[a-z0-9]+", alternative.lower())
                if word not in STOPWORDS
            }
            if words and words <= answer_words:
                matched = True
                break
        if matched:
            score += float(point["marks"])
    return score


def metrics(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, float]:
    errors = [abs(float(row[prediction_key]) - float(row["expected_marks"])) for row in rows]
    return {
        "mae": statistics.mean(errors),
        "exact": sum(error == 0 for error in errors) / len(errors),
        "within_one": sum(error <= 1 for error in errors) / len(errors),
        "overaward_rate": sum(float(row[prediction_key]) > float(row["expected_marks"]) for row in rows) / len(rows),
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a small-sample success proportion."""
    if total == 0:
        return 0.0, 0.0
    observed = successes / total
    denominator = 1 + z * z / total
    center = (observed + z * z / (2 * total)) / denominator
    half_width = z * math.sqrt(observed * (1 - observed) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="MCA_Assignment_Evaluation_Dataset")
    args = parser.parse_args()

    dataset = load_dataset(args.data_dir)
    answer_path = dataset.data_dir / "student_answers.csv"
    with answer_path.open(encoding="utf-8-sig", newline="") as handle:
        examples = list(csv.DictReader(handle))
    if not examples:
        raise SystemExit(f"No validation answers found in {answer_path}")

    model_bundle = load_nli_model()
    rows: list[dict[str, Any]] = []
    for index, example in enumerate(examples, start=1):
        question_id = example["question_id"]
        answer = example["student_answer_text_for_validation_only"]
        points = dataset.rubrics[question_id]
        question = dataset.questions[question_id]
        nli = evaluate_answer(
            answer,
            points,
            question_text=question["question"],
            reference_answer=question["reference_answer"],
            model_bundle=model_bundle,
        )
        row = {
            "student_id": example["student_id"],
            "question_id": question_id,
            "expected_marks": float(example["expected_marks_out_of_5"]),
            "lexical_marks": lexical_score(answer, points),
            "deberta_marks": float(nli["preliminary_marks"]),
            "off_topic_gate": bool(nli["off_topic"]),
        }
        rows.append(row)
        print(
            f"[{index:02d}/{len(examples)}] {row['student_id']} {question_id}: "
            f"reference={row['expected_marks']:g}, lexical={row['lexical_marks']:g}, "
            f"hybrid={row['deberta_marks']:g}"
        )

    lexical = metrics(rows, "lexical_marks")
    deberta = metrics(rows, "deberta_marks")
    print(f"\nValidation transcripts scored: {len(rows)} (OCR excluded)")
    print(f"Scoring: {DEFAULT_MODEL} + {DEFAULT_EMBEDDING_MODEL} on {model_bundle[3]}")
    print("Metric                 Lexical baseline   Hybrid pretrained")
    print(f"MAE (lower is better)  {lexical['mae']:<17.3f} {deberta['mae']:.3f}")
    print(f"Exact mark match       {lexical['exact']:<17.1%} {deberta['exact']:.1%}")
    print(f"Within 1 mark          {lexical['within_one']:<17.1%} {deberta['within_one']:.1%}")
    print(f"Over-award rate        {lexical['overaward_rate']:<17.1%} {deberta['overaward_rate']:.1%}")
    exact_count = sum(float(row["deberta_marks"]) == float(row["expected_marks"]) for row in rows)
    within_count = sum(abs(float(row["deberta_marks"]) - float(row["expected_marks"])) <= 1 for row in rows)
    exact_ci = wilson_interval(exact_count, len(rows))
    within_ci = wilson_interval(within_count, len(rows))
    print(f"Hybrid exact-match 95% CI: {exact_ci[0]:.1%}–{exact_ci[1]:.1%} ({exact_count}/{len(rows)})")
    print(f"Hybrid within-one 95% CI:  {within_ci[0]:.1%}–{within_ci[1]:.1%} ({within_count}/{len(rows)})")
    print(f"Off-topic gate activations: {sum(row['off_topic_gate'] for row in rows)}/{len(rows)}")
    print("\nTreat these as exploratory: the supplied set has only 24 answers and is not an independent test set.")


if __name__ == "__main__":
    main()
