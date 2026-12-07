"""Template-based feedback grounded in rubric decisions."""

from __future__ import annotations

from typing import Any


def generate_feedback(concepts: list[dict[str, Any]]) -> dict[str, Any]:
    covered = [row["concept"] for row in concepts if float(row.get("marks_awarded", 0)) > 0]
    missing = [
        row["concept"]
        for row in concepts
        if float(row.get("marks_awarded", 0)) <= 0
    ]
    review_statuses = {"needs review", "partial evidence", "possible contradiction", "off-topic — review"}
    review = [row["concept"] for row in concepts if row.get("status") in review_statuses]

    if covered:
        covered_text = "Your answer addresses: " + ", ".join(covered) + "."
    else:
        covered_text = "The system did not find clear evidence for the listed rubric concepts. Review the extracted answer and the preliminary result."

    if missing:
        improvement = "To strengthen the answer, explain these rubric points: " + ", ".join(missing) + "."
    else:
        improvement = "The answer includes evidence for all rubric points. Check that the OCR text is accurate."

    if review:
        review_note = "Faculty review is recommended for: " + ", ".join(review) + "."
    else:
        review_note = "Faculty must review and confirm the preliminary marks before they are finalized."

    return {
        "covered": covered,
        "missing": missing,
        "needs_review": review,
        "summary": covered_text,
        "improvement": improvement,
        "review_note": review_note,
    }
