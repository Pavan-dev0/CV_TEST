"""Streamlit interface for local, faculty-reviewed assignment evaluation."""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from src.data_loader import load_dataset, normalize_question_id, suggest_question_id
from src.evaluator import DEFAULT_MODEL, evaluate_answer, load_embedding_model, load_nli_model
from src.feedback_generator import generate_feedback
from src.ocr_extractor import extract_answer_sheet


st.set_page_config(page_title="Assignment Evaluation Assistant", page_icon="📝", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --ink: #e8edf5;
        --muted: #9ba9bc;
        --line: rgba(148, 163, 184, .18);
        --accent: #59d6c8;
        --panel: rgba(17, 27, 43, .72);
    }
    [data-testid="stAppViewContainer"] {
        background:
          radial-gradient(ellipse at 85% 0%, rgba(34, 91, 113, .20), transparent 36%),
          #0b1220;
        color: var(--ink);
    }
    [data-testid="stSidebar"] {
        background: #0d1726;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
    [data-testid="stSidebar"] a { color: var(--ink); text-decoration: none; }
    [data-testid="stSidebar"] a:hover { color: var(--accent); }
    h1, h2, h3 { letter-spacing: -.025em; }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 15px 17px;
    }
    [data-testid="stFileUploader"], [data-testid="stDataFrame"] {
        border-radius: 14px;
    }
    .workspace-kicker {
        color: var(--accent); font-size: .78rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase; margin-bottom: .35rem;
    }
    .workspace-note { color: var(--muted); font-size: .92rem; }
    .stage-label {
        color: var(--accent); font-size: .78rem; font-weight: 700;
        letter-spacing: .12em; text-transform: uppercase;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset() -> Any:
    return load_dataset()


@st.cache_resource(show_spinner="Loading local language model…")
def get_nli_model() -> Any:
    return load_nli_model()


@st.cache_resource(show_spinner="Loading local sentence embedding model…")
def get_embedding_model() -> Any:
    return load_embedding_model()


def _text_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value)


def _run_validation_in_chunks(data_dir: Path, batch_size: int = 4) -> pd.DataFrame:
    """Run validation in short-lived workers so OCR/model memory is released."""
    answers_path = data_dir / "student_answers.csv"
    answer_count = len(pd.read_csv(answers_path))
    script = Path(__file__).resolve().parent / "tests" / "validate_pipeline.py"
    chunks: list[pd.DataFrame] = []
    progress = st.progress(0, text="Preparing validation run…")
    with tempfile.TemporaryDirectory(prefix="classassign-validation-") as temp_dir:
        output_path = Path(temp_dir) / "validation_chunk.csv"
        for start in range(0, answer_count, batch_size):
            end = min(start + batch_size, answer_count)
            progress.progress(start / max(1, answer_count), text=f"Validating samples {start + 1}–{end} of {answer_count}…")
            command = [
                sys.executable, str(script), "--data-dir", str(data_dir),
                "--start-index", str(start), "--limit", str(batch_size),
                "--output", str(output_path),
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                detail = (result.stderr or result.stdout or "Validation worker failed.")[-2500:]
                raise RuntimeError(detail)
            chunks.append(pd.read_csv(output_path))
        progress.progress(1.0, text=f"Completed {answer_count} validation samples.")
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


st.markdown('<div class="workspace-kicker">Faculty workspace · local processing</div>', unsafe_allow_html=True)
st.title("Assignment Evaluation Assistant")
st.markdown('<div class="workspace-note">Review an answer sheet, verify extracted text, and inspect evidence against the marking rubric.</div>', unsafe_allow_html=True)
st.warning("Marks are preliminary until a faculty member reviews and confirms them.", icon="⚠️")

try:
    dataset = get_dataset()
except Exception as exc:
    st.error(f"Could not load the faculty question and rubric files: {exc}")
    st.info("Set DATA_DIR to the folder containing questions.csv and marking_rubric.csv.")
    st.stop()

upload_reset_nonce = st.session_state.get("upload_reset_nonce", 0)
with st.sidebar:
    st.markdown("## ◈ ClassAssign")
    st.caption("ANSWER REVIEW CONSOLE")
    st.markdown("---")
    workspace_mode = st.radio(
        "Workspace",
        ["Evaluate answer", "Dataset validation"],
        label_visibility="collapsed",
        key="workspace_mode",
    )
    if workspace_mode == "Evaluate answer":
        st.markdown("### Workflow")
        st.markdown("[01　Upload & extract](#upload-and-extract)")
        st.markdown("[02　Verify answer](#verify-answer)")
        st.markdown("[03　Evaluate rubric](#evaluate-rubric)")
        st.markdown("[04　Review report](#preliminary-evaluation)")
    st.markdown("---")
    st.markdown("**Processing**")
    st.caption("OCR and language models run locally. Uploaded answers are scored against the faculty rubric.")
    st.info("Final marks require faculty confirmation.", icon="ℹ️")

if workspace_mode == "Dataset validation":
    st.markdown('<div class="workspace-kicker">Offline benchmark · validation only</div>', unsafe_allow_html=True)
    st.title("Dataset validation")
    st.markdown(
        "Run the OCR and rubric pipeline against the answer images listed in `student_answers.csv`. "
        "These benchmark answers and marks are used only on this page; live grading does not read them."
    )
    st.warning("The sample has 24 printed answers with illustrative marks. Results are a prototype check, not proof of general grading accuracy.")
    if st.button("Run full dataset validation", type="primary", key="run_dataset_validation"):
        try:
            with st.spinner("Running validation in small batches to limit memory use…"):
                st.session_state["validation_results"] = _run_validation_in_chunks(dataset.data_dir)
        except Exception as exc:
            st.error(f"Validation did not complete: {exc}")
    validation_frame = st.session_state.get("validation_results")
    if isinstance(validation_frame, pd.DataFrame) and not validation_frame.empty:
        errors = pd.to_numeric(validation_frame["absolute_mark_error"], errors="coerce")
        scored = validation_frame.loc[errors.notna()].copy()
        errors = errors.loc[errors.notna()]
        question_accuracy = validation_frame["question_id_correct"].astype(str).str.lower().eq("true").mean()
        wer = pd.to_numeric(validation_frame["answer_word_error_rate"], errors="coerce").dropna()
        exact = int((errors == 0).sum())
        within_one = int((errors <= 1).sum())
        over_award = int((pd.to_numeric(scored["preliminary_marks"], errors="coerce") > pd.to_numeric(scored["expected_marks"], errors="coerce")).sum())
        metric_cols = st.columns(4)
        metric_cols[0].metric("Images processed", len(validation_frame))
        metric_cols[1].metric("Question ID accuracy", f"{question_accuracy:.1%}")
        metric_cols[2].metric("Mean answer WER", f"{wer.mean():.3f}" if not wer.empty else "—", help="Lower is better.")
        metric_cols[3].metric("Mean absolute mark error", f"{errors.mean():.3f}" if not errors.empty else "—", help="Lower is better.")
        st.caption(f"Exact mark agreement: {exact}/{len(scored)} · Within one mark: {within_one}/{len(scored)} · Over-awards: {over_award}/{len(scored)}")
        st.dataframe(
            validation_frame[
                ["student_id", "expected_question_id", "ocr_question_id", "question_id_correct", "ocr_backend", "ocr_confidence", "answer_word_error_rate", "expected_marks", "preliminary_marks", "absolute_mark_error", "error"]
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "Download validation results (CSV)",
            data=validation_frame.to_csv(index=False),
            file_name="classassign_validation_results.csv",
            mime="text/csv",
            key="download_validation_results",
        )
    st.stop()

st.markdown('<div id="upload-and-extract"></div>', unsafe_allow_html=True)
st.markdown('<div class="stage-label">01 · Intake</div>', unsafe_allow_html=True)
st.subheader("Upload and extract")
uploaded = st.file_uploader(
    "Choose an answer-sheet image",
    type=["png", "jpg", "jpeg"],
    key=f"answer_sheet_upload_{upload_reset_nonce}",
    help="Upload a clear image of one student answer sheet.",
)
if uploaded is None:
    st.info("Start by uploading one answer-sheet image. The app will extract the text, identify the question, and prepare a rubric-based preliminary report.")
    st.stop()

image_bytes = uploaded.getvalue()
upload_key = hashlib.sha1(image_bytes).hexdigest()[:12]
try:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
except Exception as exc:
    st.error(f"The uploaded file could not be opened as an image: {exc}")
    st.stop()

image_column, input_column = st.columns([1, 1.2], gap="large")
with image_column:
    st.image(image, caption=uploaded.name, use_container_width=True)
    ocr_clicked = st.button("Extract text with OCR", type="primary", key=f"ocr_{upload_key}")

ocr_state_key = f"ocr_result_{upload_key}"
if ocr_clicked:
    try:
        with st.spinner("Reading image with local OCR…"):
            ocr_started = time.perf_counter()
            ocr_result = extract_answer_sheet(image)
            ocr_seconds = time.perf_counter() - ocr_started
        # Some OCR engines render the zeroes in IDs like MCA001 as letter O.
        # Answer-sheet filenames often carry the canonical ID, so use that as
        # a safe fallback when the image text could not be parsed confidently.
        if not ocr_result.student_id:
            filename_id = re.search(
                r"(?i)(?<![A-Z0-9])MCA[-_ ]*([0-9OoQqIl|]{1,5})(?=[_-]|\.|$)",
                uploaded.name,
            )
            if filename_id:
                digits = filename_id.group(1).upper().translate(
                    str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "|": "1"})
                )
                ocr_result.student_id = f"MCA{digits}"
                ocr_result.warnings = [
                    warning for warning in ocr_result.warnings
                    if not warning.startswith("Student ID was not confidently identified")
                ]
                ocr_result.warnings.append("Student ID was recovered from the uploaded filename; verify it.")
        st.session_state[ocr_state_key] = ocr_result.as_dict()
        st.session_state[f"ocr_seconds_{upload_key}"] = ocr_seconds
        st.session_state[f"student_{upload_key}"] = ocr_result.student_id
        detected_question = normalize_question_id(ocr_result.question_id)
        if detected_question in dataset.questions:
            st.session_state[f"question_{upload_key}"] = detected_question
        st.session_state[f"answer_{upload_key}"] = ocr_result.answer_text
    except Exception as exc:
        st.session_state[f"ocr_error_{upload_key}"] = str(exc)

ocr_result = st.session_state.get(ocr_state_key, {})
if st.session_state.get(f"ocr_error_{upload_key}"):
    st.warning(
        "OCR could not run. You can still enter the extracted fields manually. "
        + st.session_state[f"ocr_error_{upload_key}"]
    )

question_ids = sorted(dataset.questions, key=lambda item: int(item[1:]))
ocr_question = normalize_question_id(ocr_result.get("question_id", ""))

with input_column:
    st.markdown('<div id="verify-answer"></div>', unsafe_allow_html=True)
    st.markdown('<div class="stage-label">02 · Verify</div>', unsafe_allow_html=True)
    st.subheader("Confirm student and answer")
    backend_name = ocr_result.get("backend")
    if backend_name:
        confidence = ocr_result.get("confidence")
        confidence_text = f" · mean OCR confidence {confidence:.0%}" if isinstance(confidence, (int, float)) else ""
        st.caption(f"OCR backend: {backend_name}{confidence_text}")
    if ocr_result.get("warnings"):
        for warning in ocr_result["warnings"]:
            st.warning(warning)
    student_id = st.text_input("Student ID", value=_text_cell(ocr_result.get("student_id")), key=f"student_{upload_key}")
    question_text = st.text_input(
        "Extracted question text (check OCR)",
        value=_text_cell(ocr_result.get("question_text")),
        key=f"question_text_{upload_key}",
        help="The wording can help identify the question if OCR misses its number.",
    )
    question_suggestion = suggest_question_id(question_text, dataset.questions)
    if ocr_question not in dataset.questions and question_suggestion:
        suggestion_id, suggestion_score = question_suggestion
        st.info(
            f"Question text suggests **{suggestion_id}** ({dataset.questions[suggestion_id]['question']}) "
            f"with an approximate match score of {suggestion_score:.0%}. Select the correct question below to confirm it."
        )
    elif ocr_question in dataset.questions:
        st.caption("Question number detected by OCR. Confirm it against the displayed question wording.")
    question_options = ["Choose a question…", *question_ids]
    if ocr_question in dataset.questions:
        question_default = ocr_question
    else:
        question_default = "Choose a question…"
    question_id = st.selectbox(
        "Question ID",
        question_options,
        index=question_options.index(question_default),
        key=f"question_{upload_key}",
    )
    if question_id == "Choose a question…":
        st.warning("Confirm the question before evaluation. The app will not assume Q1 when OCR cannot identify a question.")
        st.stop()
    question = dataset.questions[question_id]
    answer_text = st.text_area(
        "Extracted answer (edit if OCR made a mistake)",
        value=_text_cell(ocr_result.get("answer_text")),
        height=210,
        key=f"answer_{upload_key}",
        help="The evaluator uses this answer text. It does not use student_answers.csv or the preprocessed validation CSV.",
    )
    with st.expander("Raw OCR text"):
        st.text(ocr_result.get("raw_text", "No OCR text yet."))

st.markdown('<div id="evaluate-rubric"></div>', unsafe_allow_html=True)
st.markdown('<div class="stage-label">03 · Score</div>', unsafe_allow_html=True)
st.subheader(f"Question {question_id}: {question['question']}")
st.markdown(f"**Maximum marks:** {question['maximum_marks']:g}")
with st.expander("Faculty reference answer"):
    st.write(question["reference_answer"])

rubric_points = dataset.rubrics[question_id]
if st.button("Evaluate answer", type="primary", key=f"evaluate_{upload_key}"):
    if not answer_text.strip():
        st.error("Enter or extract an answer before evaluation.")
    else:
        try:
            with st.spinner(f"Loading cached {DEFAULT_MODEL} and checking rubric evidence…"):
                model_bundle = get_nli_model()
                embedding_bundle = get_embedding_model()
                scoring_started = time.perf_counter()
                evaluation = evaluate_answer(
                    answer_text,
                    rubric_points,
                    question_text=question["question"],
                    reference_answer=question["reference_answer"],
                    model_bundle=model_bundle,
                    embedding_bundle=embedding_bundle,
                )
                evaluation["scoring_seconds"] = time.perf_counter() - scoring_started
                st.session_state[f"evaluation_{upload_key}"] = evaluation
                st.session_state[f"evaluated_text_{upload_key}"] = answer_text
                st.session_state[f"evaluated_question_{upload_key}"] = question_id
                st.session_state.pop(f"manual_rows_{upload_key}", None)
                st.session_state.pop(f"concept_editor_{upload_key}", None)
        except Exception as exc:
            st.error(f"Evaluation could not run: {exc}")
            st.info("Install the requirements, then run `.venv312/bin/python scripts/download_models.py` once to cache DeBERTa, MiniLM and OCR weights. The evaluator does not download models automatically.")

evaluation = st.session_state.get(f"evaluation_{upload_key}")
if evaluation and (
    st.session_state.get(f"evaluated_text_{upload_key}") != answer_text
    or st.session_state.get(f"evaluated_question_{upload_key}") != question_id
):
    st.warning("The answer or question changed after the last evaluation. Click **Evaluate answer** again before reviewing or downloading the report.")
    evaluation = None
if evaluation:
    st.divider()
    st.markdown('<div id="preliminary-evaluation"></div>', unsafe_allow_html=True)
    st.markdown('<div class="stage-label">04 · Faculty review</div>', unsafe_allow_html=True)
    st.subheader("Preliminary evaluation")
    st.caption(
        f"Models: {evaluation['model_name']} + {evaluation['embedding_model_name']} · device: {evaluation['device']} · "
        f"concept decisions are evidence for faculty review, not automatic final grades."
    )
    similarity_column, semantic_column, sentence_column, timing_column = st.columns(4)
    similarity_column.metric("TF-IDF similarity to reference", f"{evaluation['tfidf_similarity']:.0%}")
    semantic_column.metric("Embedding similarity to reference", f"{evaluation['reference_embedding_similarity']:.0%}")
    sentence_column.metric("Answer sentences", evaluation["answer_sentence_count"])
    timing_column.metric("Scoring time", f"{evaluation.get('scoring_seconds', 0.0):.2f}s", help="Model loading is excluded; OCR timing is shown below.")
    ocr_elapsed = st.session_state.get(f"ocr_seconds_{upload_key}")
    if isinstance(ocr_elapsed, (int, float)):
        st.caption(f"OCR elapsed time: {ocr_elapsed:.2f}s (includes OCR model initialization on its first use).")
    st.caption("Reference similarity is shown for context only; marks come from rubric concept evidence.")
    if evaluation["off_topic"]:
        st.warning("The answer has low similarity to the faculty reference answer. Marks were set to zero and require faculty review.")
    with st.expander("Preprocessed answer"):
        st.code(evaluation["preprocessed_answer"]["cleaned_text"] or "No answer text after preprocessing.")
    initial_rows = evaluation["concepts"]
    if f"manual_rows_{upload_key}" not in st.session_state:
        st.session_state[f"manual_rows_{upload_key}"] = pd.DataFrame(initial_rows)
    concept_frame = st.session_state[f"manual_rows_{upload_key}"]
    display_columns = [
        "concept", "available_marks", "marks_awarded", "status", "evidence",
        "entailment_score", "neutral_score", "contradiction_score",
        "embedding_similarity",
    ]
    edited = st.data_editor(
        concept_frame[display_columns],
        key=f"concept_editor_{upload_key}",
        hide_index=True,
        use_container_width=True,
        disabled=[column for column in display_columns if column != "marks_awarded"],
        column_config={
            "concept": st.column_config.TextColumn("Rubric concept"),
            "available_marks": st.column_config.NumberColumn("Available", format="%.1f"),
            "marks_awarded": st.column_config.NumberColumn("Awarded (editable)", min_value=0.0, max_value=float(question["maximum_marks"]), step=0.5, format="%.1f"),
            "status": st.column_config.TextColumn("Model decision"),
            "evidence": st.column_config.TextColumn("Answer evidence", width="large"),
            "entailment_score": st.column_config.NumberColumn("Entailment", format="%.2f"),
            "neutral_score": st.column_config.NumberColumn("Neutral", format="%.2f"),
            "contradiction_score": st.column_config.NumberColumn("Contradiction", format="%.2f"),
            "embedding_similarity": st.column_config.NumberColumn("Semantic similarity", format="%.2f"),
        },
    )
    # Store edits so the downloadable report and feedback use faculty-reviewed values.
    st.session_state[f"manual_rows_{upload_key}"] = edited
    safe_awards = []
    for index, row in edited.iterrows():
        max_point = float(initial_rows[index]["available_marks"])
        try:
            award = float(row["marks_awarded"])
        except (TypeError, ValueError):
            award = 0.0
        safe_awards.append(max(0.0, min(max_point, award)))
    edited_awards = []
    for _, row in edited.iterrows():
        try:
            edited_awards.append(float(row["marks_awarded"]))
        except (TypeError, ValueError):
            edited_awards.append(0.0)
    if any(abs(left - right) > 1e-9 for left, right in zip(safe_awards, edited_awards)):
        st.warning("An entered concept mark exceeded its rubric allocation; the exported mark will be capped at that concept’s available marks.")
    total = min(float(question["maximum_marks"]), sum(safe_awards))
    reviewer = st.text_input("Faculty reviewer", key=f"reviewer_{upload_key}")
    covered_rows = []
    for idx, row in enumerate(edited.to_dict(orient="records")):
        updated = dict(row)
        updated["marks_awarded"] = safe_awards[idx]
        updated["status"] = "faculty awarded" if safe_awards[idx] > 0 and row["status"] != "covered" else row["status"]
        covered_rows.append(updated)
    feedback = generate_feedback(covered_rows)

    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Preliminary marks", f"{total:g} / {question['maximum_marks']:g}")
    metric_b.metric("Covered concepts", str(sum(1 for value in safe_awards if value > 0)))
    metric_c.metric(
        "Items flagged for review",
        str(sum(1 for row in covered_rows if row["status"] in {"needs review", "partial evidence", "off-topic — review", "possible contradiction"})),
        help="Every mark is preliminary and requires faculty confirmation, even when no rubric item is flagged.",
    )
    st.markdown(f"**Feedback:** {feedback['summary']} {feedback['improvement']}")
    st.info(feedback["review_note"])
    reviewer_decision = st.radio("Review status", ["Preliminary — not yet confirmed", "Faculty reviewed"], horizontal=True, key=f"review_status_{upload_key}")
    reviewer_valid = reviewer_decision != "Faculty reviewed" or bool(reviewer.strip())
    if not reviewer_valid:
        st.error("Enter the faculty reviewer’s name before marking this report as reviewed.")

    st.markdown("#### Export reviewed report")
    st.caption("Download the complete decision record, a compact summary, or concept-level evidence.")

    report = {
        "student_id": student_id,
        "question_id": question_id,
        "question": question["question"],
        "maximum_marks": question["maximum_marks"],
        "preliminary_marks": total,
        "review_status": reviewer_decision,
        "faculty_reviewer": reviewer,
        "answer_text": answer_text,
        "preprocessed_answer": evaluation["preprocessed_answer"]["cleaned_text"],
        "tfidf_reference_similarity": evaluation["tfidf_similarity"],
        "embedding_reference_similarity": evaluation["reference_embedding_similarity"],
        "model": evaluation["model_name"],
        "embedding_model": evaluation["embedding_model_name"],
        "scoring_seconds_after_model_load": evaluation.get("scoring_seconds"),
        "ocr_elapsed_seconds": st.session_state.get(f"ocr_seconds_{upload_key}"),
        "concepts": covered_rows,
        "feedback": feedback,
    }
    st.download_button(
        "Download evaluation report (JSON)",
        data=json.dumps(report, ensure_ascii=False, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value)),
        file_name=f"evaluation_{student_id or 'student'}_{question_id}.json",
        mime="application/json",
        key=f"download_json_{upload_key}",
        disabled=not reviewer_valid,
    )
    flat_report = pd.DataFrame([{
        "student_id": student_id,
        "question_id": question_id,
        "maximum_marks": question["maximum_marks"],
        "preliminary_marks": total,
        "review_status": reviewer_decision,
        "faculty_reviewer": reviewer,
        "tfidf_reference_similarity": evaluation["tfidf_similarity"],
        "embedding_reference_similarity": evaluation["reference_embedding_similarity"],
        "covered_concepts": "; ".join(feedback["covered"]),
        "missing_or_unawarded_concepts": "; ".join(feedback["missing"]),
        "answer_text": answer_text,
    }])
    st.download_button(
        "Download summary (CSV)",
        data=flat_report.to_csv(index=False),
        file_name=f"evaluation_{student_id or 'student'}_{question_id}.csv",
        mime="text/csv",
        key=f"download_csv_{upload_key}",
        disabled=not reviewer_valid,
    )
    detailed_frame = pd.DataFrame(covered_rows)
    detailed_frame.insert(0, "student_id", student_id)
    detailed_frame.insert(1, "question_id", question_id)
    detailed_frame.insert(2, "preliminary_total", total)
    st.download_button(
        "Download concept evidence (CSV)",
        data=detailed_frame.to_csv(index=False),
        file_name=f"evaluation_concepts_{student_id or 'student'}_{question_id}.csv",
        mime="text/csv",
        key=f"download_concepts_{upload_key}",
        disabled=not reviewer_valid,
    )

    if st.button("Evaluate another answer sheet", key=f"evaluate_another_{upload_key}"):
        st.session_state["upload_reset_nonce"] = upload_reset_nonce + 1
        st.rerun()
