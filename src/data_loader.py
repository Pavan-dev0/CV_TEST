"""Load faculty questions and rubrics from the project dataset."""

from __future__ import annotations

import os
import difflib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class Dataset:
    questions: dict[str, dict[str, Any]]
    rubrics: dict[str, list[dict[str, Any]]]
    data_dir: Path


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the canonical dataset directory, allowing DATA_DIR override."""
    selected = Path(data_dir or os.environ.get("DATA_DIR", DEFAULT_DATA_DIR)).expanduser()
    if not selected.is_absolute():
        selected = PROJECT_ROOT / selected
    selected = selected.resolve()
    if not selected.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {selected}")
    return selected


def load_dataset(data_dir: str | Path | None = None) -> Dataset:
    """Load and validate questions.csv and marking_rubric.csv.

    student_answers.csv is deliberately not loaded here: that file is reserved
    for offline validation and must never be a source of live grading answers.
    """
    root = resolve_data_dir(data_dir)
    questions_path = root / "questions.csv"
    rubric_path = root / "marking_rubric.csv"
    for path in (questions_path, rubric_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required faculty data file is missing: {path}")

    questions_frame = pd.read_csv(questions_path).fillna("")
    rubric_frame = pd.read_csv(rubric_path).fillna("")
    required_questions = {"question_id", "question", "maximum_marks", "reference_answer"}
    required_rubric = {"question_id", "concept_or_expected_point", "marks"}
    missing_questions = required_questions - set(questions_frame.columns)
    missing_rubric = required_rubric - set(rubric_frame.columns)
    if missing_questions:
        raise ValueError(f"questions.csv is missing columns: {', '.join(sorted(missing_questions))}")
    if missing_rubric:
        raise ValueError(f"marking_rubric.csv is missing columns: {', '.join(sorted(missing_rubric))}")

    questions: dict[str, dict[str, Any]] = {}
    for row in questions_frame.to_dict(orient="records"):
        question_id = normalize_question_id(row.get("question_id", ""))
        if not question_id:
            raise ValueError("questions.csv contains a blank or invalid question_id")
        if question_id in questions:
            raise ValueError(f"questions.csv contains duplicate question_id {question_id}")
        try:
            maximum = float(row["maximum_marks"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid maximum_marks for {question_id}") from exc
        questions[question_id] = {
            **row,
            "question_id": question_id,
            "maximum_marks": maximum,
        }

    rubrics: dict[str, list[dict[str, Any]]] = {}
    for row in rubric_frame.to_dict(orient="records"):
        question_id = normalize_question_id(row.get("question_id", ""))
        concept = str(row.get("concept_or_expected_point", "")).strip()
        if not question_id or not concept:
            raise ValueError("marking_rubric.csv contains a blank question_id or concept")
        try:
            marks = float(row["marks"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid rubric marks for {question_id}: {concept}") from exc
        rubrics.setdefault(question_id, []).append({**row, "question_id": question_id, "marks": marks})

    missing_rubrics = set(questions) - set(rubrics)
    unknown_questions = set(rubrics) - set(questions)
    if missing_rubrics:
        raise ValueError(f"No rubric rows found for: {', '.join(sorted(missing_rubrics))}")
    if unknown_questions:
        raise ValueError(f"Rubric references unknown questions: {', '.join(sorted(unknown_questions))}")
    for question_id, points in rubrics.items():
        total = sum(point["marks"] for point in points)
        maximum = questions[question_id]["maximum_marks"]
        if total > maximum:
            raise ValueError(f"Rubric total for {question_id} ({total:g}) exceeds maximum ({maximum:g})")

    return Dataset(questions=questions, rubrics=rubrics, data_dir=root)


def normalize_question_id(value: object) -> str:
    """Normalize common OCR and CSV spellings to Q<number>."""
    import re

    raw = str(value or "").strip().upper()
    match = re.search(r"(?:QUESTION\s*(?:ID)?\s*|Q\s*\.?\s*)([0-9IL]+)", raw)
    if not match:
        return ""
    number = match.group(1).replace("I", "1").replace("L", "1")
    return f"Q{int(number)}" if number.isdigit() else ""


def suggest_question_id(
    question_text: str,
    questions: dict[str, dict[str, Any]],
    *,
    minimum_score: float = 0.48,
    minimum_margin: float = 0.04,
) -> tuple[str, float] | None:
    """Suggest a question from OCR wording, returning None when ambiguous."""
    words = re.findall(r"[a-z0-9]+", str(question_text or "").lower())
    if len(words) < 3:
        return None
    query = " ".join(words)
    query_set = set(words)
    ranked: list[tuple[float, str]] = []
    for question_id, question in questions.items():
        candidate_words = re.findall(r"[a-z0-9]+", str(question.get("question", "")).lower())
        candidate = " ".join(candidate_words)
        candidate_set = set(candidate_words)
        overlap = len(query_set & candidate_set) / max(1, len(query_set | candidate_set))
        score = 0.7 * difflib.SequenceMatcher(None, query, candidate).ratio() + 0.3 * overlap
        ranked.append((score, question_id))
    ranked.sort(reverse=True)
    if not ranked:
        return None
    best_score, best_id = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else 0.0
    if best_score >= minimum_score and best_score - second_score >= minimum_margin:
        return best_id, best_score
    return None


def resolve_answer_image(answer_image: str, data_dir: str | Path | None = None) -> Path:
    """Resolve an image path stored in student_answers.csv across dataset copies."""
    root = resolve_data_dir(data_dir)
    raw = Path(str(answer_image))
    candidates = [
        raw if raw.is_absolute() else root / raw,
        root / "answer_images" / raw.name,
        PROJECT_ROOT / "data" / "answer_images" / raw.name,
        PROJECT_ROOT / "MCA_Assignment_Evaluation_Dataset" / "answer_images" / raw.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    tried = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find answer image {answer_image!r}. Tried:\n{tried}")
