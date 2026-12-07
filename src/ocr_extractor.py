"""Local OCR adapters and parsing for the supplied answer-sheet format."""

from __future__ import annotations

import os
import re
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any


@dataclass
class OCRResult:
    student_id: str
    question_id: str
    question_text: str
    answer_text: str
    raw_text: str
    confidence: float | None
    backend: str
    warnings: list[str]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=1)
def _get_paddle_reader() -> tuple[Any, int]:
    from paddleocr import PaddleOCR  # type: ignore[import-not-found]

    try:
        reader = PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_recognition_model_name="PP-OCRv6_medium_rec",
            # The supplied sheet scans are upright; skipping these optional
            # classifiers avoids two model passes for every page.
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            # PaddlePaddle 3.3.x CPU oneDNN currently fails on some PP-OCR
            # graphs with an unsupported PIR double-array attribute.
            enable_mkldnn=False,
        )
        api_version = 3
    except (TypeError, ValueError):
        # Older PaddleOCR releases expose the 2.x API and its English model.
        reader = PaddleOCR(lang="en", use_angle_cls=True, show_log=False)
        api_version = 2

    return reader, api_version


@lru_cache(maxsize=1)
def _get_easy_reader() -> Any:
    import easyocr  # type: ignore[import-not-found]

    return easyocr.Reader(["en"], gpu=_use_gpu())


def _paddle_lines(image: Any) -> tuple[list[str], list[float]]:
    """Run PP-OCRv6 medium when installed, accepting PaddleOCR 2.x/3.x APIs."""
    reader, api_version = _get_paddle_reader()
    if api_version == 3 and hasattr(reader, "predict"):
        result = reader.predict(image)
        lines: list[str] = []
        scores: list[float] = []
        for page in result or []:
            data = page
            if hasattr(page, "json"):
                data = page.json
            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except json.JSONDecodeError:
                    continue
            if isinstance(data, dict) and "res" in data and isinstance(data["res"], dict):
                data = data["res"]
            if isinstance(data, dict):
                page_lines = data.get("rec_texts", []) or []
                page_scores = data.get("rec_scores", []) or []
                lines.extend(str(line) for line in page_lines if str(line).strip())
                scores.extend(float(score) for score in page_scores if score is not None)
        return lines, scores

    result = reader.ocr(image, cls=True)
    lines = []
    scores = []
    for page in result or []:
        for item in page or []:
            try:
                text, score = item[1]
                if str(text).strip():
                    lines.append(str(text))
                    scores.append(float(score))
            except (IndexError, TypeError, ValueError):
                continue
    return lines, scores


def _easyocr_lines(image: Any) -> tuple[list[str], list[float]]:
    reader = _get_easy_reader()
    results = reader.readtext(image, detail=1, paragraph=False)
    return [str(item[1]) for item in results], [float(item[2]) for item in results]


def _tesseract_lines(image: Any) -> tuple[list[str], list[float]]:
    import pytesseract  # type: ignore[import-not-found]
    from PIL import Image

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT, config="--psm 6")
    lines: list[str] = []
    scores: list[float] = []
    grouped: dict[tuple[str, str, str, str], list[str]] = {}
    for idx, word in enumerate(data.get("text", [])):
        word = str(word).strip()
        if not word:
            continue
        key = tuple(str(data.get(k, [""] * len(data["text"]))[idx]) for k in ("block_num", "par_num", "line_num", "page_num"))
        grouped.setdefault(key, []).append(word)
        try:
            score = float(data.get("conf", [])[idx])
            if score >= 0:
                scores.append(score / 100.0)
        except (IndexError, TypeError, ValueError):
            pass
    lines = [" ".join(words) for words in grouped.values()]
    return lines, scores


def _use_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _preprocess_for_ocr(image: Any) -> Any:
    """Upscale and normalize a sheet before OCR; leave page content intact."""
    import cv2
    import numpy as np

    array = np.asarray(image)
    if array.ndim == 3:
        gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    else:
        gray = array
    height, width = gray.shape[:2]
    # The supplied sheets are small page scans. Upscaling gives text detectors
    # more pixels while avoiding unnecessarily large tensors for phone photos.
    scale = min(1.5, 1400.0 / max(height, width))
    if scale > 1.05:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.medianBlur(gray, 3)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # Keep three channels for PaddleOCR's page-orientation pipeline. Avoid a
    # hard threshold that can erase faint strokes or punctuation on photos.
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def run_ocr(image: Any, backend: str | None = None) -> tuple[str, float | None, str, list[str]]:
    """Return raw OCR text, mean confidence, selected backend, and warnings.

    `auto` prefers PaddleOCR PP-OCRv6, then EasyOCR, then local Tesseract.
    A specific backend can be selected with OCR_BACKEND=paddle|easyocr|tesseract.
    """
    selected = (backend or os.environ.get("OCR_BACKEND", "auto")).strip().lower()
    if selected not in {"auto", "paddle", "easyocr", "tesseract"}:
        raise ValueError("OCR_BACKEND must be auto, paddle, easyocr, or tesseract")

    choices = ["paddle", "easyocr", "tesseract"] if selected == "auto" else [selected]
    warnings: list[str] = []
    errors: list[str] = []
    functions = {"paddle": _paddle_lines, "easyocr": _easyocr_lines, "tesseract": _tesseract_lines}
    ocr_image = image
    try:
        import numpy as np
        from PIL import Image

        if isinstance(image, Image.Image):
            ocr_image = np.asarray(image.convert("RGB"))
        ocr_image = _preprocess_for_ocr(ocr_image)
    except ImportError:
        pass
    for name in choices:
        try:
            lines, scores = functions[name](ocr_image)
            text = "\n".join(line.strip() for line in lines if line.strip()).strip()
            if not text:
                errors.append(f"{name} returned no text")
                continue
            confidence = sum(scores) / len(scores) if scores else None
            if name != choices[0]:
                reason = errors[-1].split(":", 1)[-1].strip() if errors else "preferred backend unavailable"
                warnings.append(f"Using {name}; {choices[0]} OCR failed: {reason[:220]}")
            return text, confidence, name, warnings
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            if selected != "auto":
                break
    raise RuntimeError("OCR failed. " + " | ".join(errors))


def parse_answer_sheet(raw_text: str, confidence: float | None = None, backend: str = "unknown", warnings: list[str] | None = None) -> OCRResult:
    """Parse student ID, question ID, question text, and answer from OCR lines."""
    text = (raw_text or "").replace("\r", "\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    joined = "\n".join(lines)

    # OCR often reads the zero in IDs such as MCA001 as the letter O (MCAOO1).
    # Look next to the explicit label first, then fall back to an unlabeled ID.
    id_pattern = r"\bM\s*C\s*A\s*[-_ ]?\s*([0-9OoQqIl|]{1,5})\b"
    id_label = re.search(r"\bSTUDENT\s*(?:ID|NO\.?|NUMBER)\s*[:#-]?\s*", joined, re.IGNORECASE)
    id_search_text = joined[id_label.end():] if id_label else joined
    student_match = re.search(id_pattern, id_search_text, re.IGNORECASE)
    if student_match is None and id_label:
        student_match = re.search(id_pattern, joined, re.IGNORECASE)
    if student_match:
        digits = student_match.group(1).upper().translate(str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "|": "1"}))
        student_id = f"MCA{digits}"
    else:
        student_id = ""
    question_match = re.search(r"\b(?:QUESTION\s*(?:ID)?|Q)\s*\.?\s*([0-9IL]{1,2})\b", joined, re.IGNORECASE)
    question_id = ""
    if question_match:
        number = question_match.group(1).upper().replace("I", "1").replace("L", "1")
        question_id = f"Q{int(number)}" if number.isdigit() else ""

    # Match the answer-field label as its own OCR line. An unanchored search
    # incorrectly treats the page heading "STUDENT ANSWER SHEET" as the field.
    answer_match = re.search(
        r"(?im)^[ \t]*(?:STUDENT[ \t]+)?ANSWER(?:[ \t]*[:\-][ \t]*(.*)|[ \t]*)$", joined
    )
    answer_text = ""
    if answer_match:
        answer_text = "\n".join(
            part.strip() for part in (answer_match.group(1) or "", joined[answer_match.end():]) if part.strip()
        )
    answer_text = re.split(r"(?im)^\s*END\s+OF\s+ANSWER\s*$", answer_text)[0].strip()
    question_text = ""
    question_label = re.search(r"(?im)^\s*QUESTION(?:\s*ID)?\s*[:#-]?\s*(.*)$", joined)
    if question_match:
        question_text = joined[question_match.end():answer_match.start() if answer_match else len(joined)].strip(" \n:-")
    elif question_label:
        question_text = "\n".join(
            part.strip(" \t:-")
            for part in (
                question_label.group(1),
                joined[question_label.end():answer_match.start() if answer_match else len(joined)],
            )
            if part.strip(" \t:-")
        ).strip()
    notes = list(warnings or [])
    if not student_id:
        notes.append("Student ID was not confidently identified; review it before evaluation.")
    if not question_id:
        notes.append("Question ID was not confidently identified; enter or correct it before evaluation.")
    if confidence is not None and confidence < 0.50:
        notes.append("OCR confidence is low; carefully correct the extracted fields before evaluation.")
    if not answer_text:
        notes.append("No answer label was found; enter the answer text manually before evaluation.")
        # Preserve content for manual correction when the printed label was missed.
        answer_text = joined
    return OCRResult(student_id, question_id, question_text, answer_text, joined, confidence, backend, notes)


def extract_answer_sheet(image: Any, backend: str | None = None) -> OCRResult:
    raw_text, confidence, selected, warnings = run_ocr(image, backend=backend)
    return parse_answer_sheet(raw_text, confidence=confidence, backend=selected, warnings=warnings)
