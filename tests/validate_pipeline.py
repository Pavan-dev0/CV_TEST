"""Batch validation only; student_answers.csv is never used by the live app.

Run from the repository root after the OCR and NLI weights are available:
    python tests/validate_pipeline.py
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_dataset, resolve_answer_image  # noqa: E402
from src.evaluator import evaluate_answer, load_nli_model  # noqa: E402
from src.ocr_extractor import extract_answer_sheet  # noqa: E402


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = re.findall(r"[a-z0-9]+", (reference or "").lower())
    hyp = re.findall(r"[a-z0-9]+", (hypothesis or "").lower())
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for row_index, ref_word in enumerate(ref, start=1):
        current = [row_index]
        for col_index, hyp_word in enumerate(hyp, start=1):
            current.append(min(
                current[-1] + 1,
                previous[col_index] + 1,
                previous[col_index - 1] + (ref_word != hyp_word),
            ))
        previous = current
    return previous[-1] / len(ref)


def run(
    data_dir: str | None = None,
    output: str | None = None,
    start_index: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    dataset = load_dataset(data_dir)
    validation_path = dataset.data_dir / "student_answers.csv"
    if not validation_path.is_file():
        raise FileNotFoundError(f"Validation-only file not found: {validation_path}")
    with validation_path.open(encoding="utf-8-sig", newline="") as handle:
        examples = list(csv.DictReader(handle))
    if start_index < 0 or start_index >= len(examples):
        raise ValueError(f"start_index must be between 0 and {max(0, len(examples) - 1)}")
    examples = examples[start_index:start_index + limit if limit is not None else None]
    required = {"student_id", "question_id", "answer_image", "student_answer_text_for_validation_only", "expected_marks_out_of_5"}
    missing = required - set(examples[0]) if examples else required
    if missing:
        raise ValueError(f"student_answers.csv is missing required validation columns: {', '.join(sorted(missing))}")

    model_bundle = load_nli_model()
    records: list[dict[str, Any]] = []
    for index, example in enumerate(examples, start=1):
        record: dict[str, Any] = {
            "student_id": example["student_id"],
            "expected_question_id": example["question_id"],
            "ocr_question_id": "",
            "question_id_correct": False,
            "ocr_backend": "",
            "ocr_confidence": "",
            "answer_word_error_rate": "",
            "preliminary_marks": "",
            "tfidf_reference_similarity": "",
            "embedding_reference_similarity": "",
            "off_topic_gate": "",
            "expected_marks": float(example["expected_marks_out_of_5"]),
            "absolute_mark_error": "",
            "error": "",
        }
        try:
            image_path = resolve_answer_image(example["answer_image"], dataset.data_dir)
            with Image.open(image_path) as source_image:
                ocr = extract_answer_sheet(source_image.convert("RGB"))
            record["ocr_question_id"] = ocr.question_id
            record["question_id_correct"] = ocr.question_id == example["question_id"]
            record["ocr_backend"] = ocr.backend
            record["ocr_confidence"] = ocr.confidence if ocr.confidence is not None else ""
            record["answer_word_error_rate"] = word_error_rate(
                example["student_answer_text_for_validation_only"], ocr.answer_text
            )
            if ocr.question_id not in dataset.questions:
                record["error"] = "OCR question ID missing or not in faculty question file; scoring skipped."
            else:
                evaluation = evaluate_answer(
                    ocr.answer_text,
                    dataset.rubrics[ocr.question_id],
                    question_text=dataset.questions[ocr.question_id]["question"],
                    reference_answer=dataset.questions[ocr.question_id]["reference_answer"],
                    model_bundle=model_bundle,
                )
                marks = float(evaluation["preliminary_marks"])
                record["preliminary_marks"] = marks
                record["tfidf_reference_similarity"] = evaluation["tfidf_similarity"]
                record["embedding_reference_similarity"] = evaluation["reference_embedding_similarity"]
                record["off_topic_gate"] = evaluation["off_topic"]
                record["absolute_mark_error"] = abs(marks - record["expected_marks"])
        except Exception as exc:
            record["error"] = str(exc)
        records.append(record)
        print(f"[{index}/{len(examples)}] {record['student_id']} {record['expected_question_id']}: {record['error'] or 'complete'}")

    output_path = Path(output) if output else PROJECT_ROOT / "validation_results.csv"
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]) if records else [])
        if records:
            writer.writeheader()
            writer.writerows(records)

    scored = [row for row in records if row["absolute_mark_error"] != ""]
    question_accuracy = sum(bool(row["question_id_correct"]) for row in records) / len(records) if records else 0.0
    mean_wer = statistics.mean(float(row["answer_word_error_rate"]) for row in records if row["answer_word_error_rate"] != "") if records else 0.0
    mae = statistics.mean(float(row["absolute_mark_error"]) for row in scored) if scored else None
    exact = sum(float(row["absolute_mark_error"]) == 0 for row in scored)
    within_one = sum(float(row["absolute_mark_error"]) <= 1 for row in scored)
    over_award = sum(float(row["preliminary_marks"]) > float(row["expected_marks"]) for row in scored)
    print("\nValidation summary (benchmark marks are illustrative):")
    print(f"Images processed: {len(records)}")
    print(f"Question ID accuracy: {question_accuracy:.1%}")
    print(f"Mean OCR answer WER: {mean_wer:.3f} (lower is better)")
    print(f"Mean absolute mark error: {mae:.3f}" if mae is not None else "Mean absolute mark error: unavailable")
    print(f"Exact mark agreement: {exact}/{len(scored)} ({exact / len(scored):.1%})" if scored else "Exact mark agreement: unavailable")
    print(f"Within one mark: {within_one}/{len(scored)} ({within_one / len(scored):.1%})" if scored else "Within one mark: unavailable")
    print(f"Over-award rate: {over_award}/{len(scored)} ({over_award / len(scored):.1%})" if scored else "Over-award rate: unavailable")
    print(f"Off-topic gate activations: {sum(row['off_topic_gate'] is True for row in scored)}/{len(scored)}" if scored else "Off-topic gate activations: unavailable")
    print(f"Detailed results: {output_path}")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate OCR and rubric evaluation on the provided benchmark images.")
    parser.add_argument("--data-dir", help="Folder containing questions.csv, marking_rubric.csv, and student_answers.csv")
    parser.add_argument("--output", help="CSV output path (default: validation_results.csv in project root)")
    parser.add_argument("--start-index", type=int, default=0, help="Zero-based starting row for memory-limited batches")
    parser.add_argument("--limit", type=int, help="Maximum number of answers to process in this run")
    args = parser.parse_args()
    run(data_dir=args.data_dir, output=args.output, start_index=args.start_index, limit=args.limit)
