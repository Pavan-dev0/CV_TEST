# Intelligent Student Assignment Evaluation Assistant

A local Streamlit prototype that reads a student answer-sheet image, identifies the question, checks answer evidence against the faculty rubric, and presents **preliminary marks for faculty review**.

## What it does

1. Accepts a JPG or PNG answer-sheet image.
2. Runs local OCR and extracts the student ID, question ID, question text, and answer text. The extracted answer is editable.
3. Loads the matching question and rubric from faculty CSV files.
4. Cleans the answer while preserving negation, checks each rubric point using direct/synonym evidence plus pretrained sentence-level semantic models, and shows supporting evidence. Strong evidence earns full rubric credit; supported borderline evidence may receive half credit and a review flag.
5. Calculates a rubric-based preliminary total and feedback. Faculty can edit marks and download a JSON report or CSV summary.
6. Shows TF-IDF and embedding similarity to the faculty reference answer. A very low-similarity answer is assigned zero preliminary marks and flagged for review; similarity alone never awards marks.

The app does not use `student_answers.csv` or `preprocessed_student_answers.csv` to evaluate an uploaded answer. Those files are for validation only. A faculty member must review and confirm marks before they are finalized.

## Dataset layout

The repository's `data/` folder is the default source of faculty data:

```text
data/
├── questions.csv
├── marking_rubric.csv
├── student_answers.csv      # validation only
└── answer_images/           # 24 printed-text sample images
```

`student_answers.csv` contains validation answers and illustrative expected marks. Do not use those columns as live model inputs. The benchmark is small and is not a universal grading standard.

You can point the app at a different dataset folder by setting `DATA_DIR` to a directory containing `questions.csv` and `marking_rubric.csv`. The batch validation command also requires `student_answers.csv` in that folder.

## Setup

Use Python 3.10–3.12. PaddlePaddle wheels depend on operating system and Python version; use the matching CPU or GPU installation instructions if the default package install does not fit your machine.

```bash
python3.12 -m venv .venv312
.venv312/bin/python -m pip install --upgrade pip
.venv312/bin/python -m pip install -r requirements.txt
```

The app needs local OCR weights and two language-model weights. To make their download explicit, run this setup command when you are ready:

```bash
.venv312/bin/python scripts/download_models.py
```

The Hugging Face models are cached under `.model_cache/` (ignored by Git); PaddleOCR stores its models in its local cache. The download requires internet access once. Do not commit model weights to the Git repo.

Start the app after the weights are cached:

```bash
.venv312/bin/streamlit run app.py
```

After setup, inference runs locally. The application does not send student images or answers to an external grading service. To prepare a fully offline machine, run the download script on an approved connected machine and transfer the model caches through an approved method.

## Pretrained models

- **OCR:** PaddleOCR PP-OCRv6 medium is attempted first. The app falls back to EasyOCR and then local Tesseract if an earlier backend is unavailable or fails. Choose a backend with `OCR_BACKEND=paddle`, `OCR_BACKEND=easyocr`, or `OCR_BACKEND=tesseract`; `auto` is the default.
- **Rubric concept entailment:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, loaded locally through Transformers. Override it with `NLI_MODEL_NAME` if needed.
- **Sentence embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, mean-pooled locally through Transformers for per-sentence semantic similarity. Override it with `EMBEDDING_MODEL_NAME` if needed.

These general-purpose models have not been trained on this course's marking decisions. Direct/curated-synonym evidence and NLI/embedding evidence support a preliminary concept decision; the rubric determines mark values. TF-IDF and embedding similarities are displayed for review. Thresholds are prototype settings, not calibrated academic standards. Faculty must review preliminary marks.

## Validation

Run the batch evaluation after model weights and dependencies are available:

```bash
python tests/validate_pipeline.py
```

To compare pretrained scoring against a strict no-model lexical baseline using validation transcripts (OCR excluded):

```bash
python scripts/compare_pretrained_vs_baseline.py
```

The command reads each image from the dataset, compares OCR text to validation-only answer text, checks question-ID recognition, compares preliminary marks with the illustrative benchmark, and writes `validation_results.csv`. It reports OCR word error rate, question-ID accuracy, and mean absolute mark error. Inspect the mismatches manually; 24 examples are too few to establish broad grading accuracy or safely tune a model to each expected score.

The Streamlit **Dataset validation** workspace runs this benchmark in four-image worker batches, displays the per-image results and aggregate metrics, and offers the CSV for download. It reads `student_answers.csv` only in this separate validation workflow.

Latest full run after the OCR preprocessing changes (24 supplied printed images):

| Measure | Result |
| --- | ---: |
| Question ID accuracy | 24/24 (100%) |
| Mean OCR answer word error rate | 0.003 |
| Mean absolute mark error | 0.292 / 5 |
| Exact benchmark mark agreement | 18/24 (75%) |
| Within one mark | 23/24 (95.8%) |
| Over-awards | 4/24 (16.7%) |

These benchmark labels are illustrative, and the sample is small. Treat the results as a check of this supplied dataset, not as evidence of general grading accuracy.

On this machine, a warm single-image OCR pass on `MCA002_Q7.png` took 10.61 s with PaddleOCR PP-OCRv6 medium at 99.5% confidence. Q7 rubric scoring took 1.42 s after both language models were loaded. Timing is hardware- and image-dependent; OCR is slightly above the execution-plan target of 10 s per image. The scoring timing excludes model loading.

Optional paths:

```bash
python tests/validate_pipeline.py --data-dir /path/to/dataset --output /tmp/validation.csv
```

## Project structure

```text
app.py
src/
├── data_loader.py          # Questions and rubric validation/lookups
├── ocr_extractor.py        # OCR adapters and answer-sheet field parsing
├── evaluator.py            # Preprocessing, similarity, NLI/embedding concept evidence, rubric marks
└── feedback_generator.py   # Feedback from covered/missing concepts
tests/
└── validate_pipeline.py   # Offline benchmark validation; not live grading
data/
```

## Current limitations

- The provided images contain printed text; handwriting support is not promised.
- OCR field parsing expects labels such as “Student ID”, “Question”, and “Student Answer”. Review and correct the extracted text when labels are missing or OCR is uncertain.
- General NLI outputs can misjudge domain concepts, negation, or equivalent phrasing. Review evidence and borderline decisions.
- The model threshold is a prototype setting. The instructor's rubric and faculty review remain authoritative.
- The app is a local prototype; it does not provide user authentication, permanent grade storage, or a production audit trail.
