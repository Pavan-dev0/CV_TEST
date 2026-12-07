# ClassAssign setup and execution guide

This guide explains how to install and run the Intelligent Student Assignment Evaluation Assistant from a fresh project folder.

## 1. What you need

- A 64-bit computer. Linux is the setup documented below.
- Python **3.10, 3.11, or 3.12**. Python 3.12 is recommended for the included PaddleOCR/PaddlePaddle dependencies.
- Internet access for installing packages and downloading the pretrained model files the first time.
- A few gigabytes of free disk space for Python packages and model caches.

The project was prepared and validated with Python 3.12. Python 3.13/3.14 may not have compatible PaddlePaddle wheels for these requirements.

## 2. Extract the ZIP

Extract `ClassAssign_Project.zip` to a folder you can write to, then open a terminal in the extracted `ClassAssign` folder. The folder should contain `app.py`, `requirements.txt`, `src/`, and `data/`.

For example:

```bash
cd ~/Documents/ClassAssign
```

## 3. Create an isolated Python environment

On Linux, create the virtual environment with Python 3.12:

```bash
python3.12 -m venv .venv312
```

If the command is missing, install Python 3.12 and its `venv` support through your Linux distribution, then repeat this step. Keep the virtual environment inside the project folder; it is intentionally not included in the ZIP.

You can run all following commands by calling `.venv312/bin/python` directly. This avoids shell-specific activation problems. If you prefer activation:

```bash
# Bash
source .venv312/bin/activate

# Fish shell (use this file, not activate)
source .venv312/bin/activate.fish
```

## 4. Install the Python packages

```bash
.venv312/bin/python -m pip install --upgrade pip
.venv312/bin/python -m pip install -r requirements.txt
```

The requirements install Streamlit for the interface, pandas and NumPy for data, Transformers and PyTorch for language models, PaddleOCR/PaddlePaddle for OCR, plus OpenCV and image support.

If installation reports that no `paddlepaddle` distribution is available, first confirm that the environment is Python 3.12 on a supported 64-bit platform. PaddlePaddle wheels vary by operating system and Python version; use the matching CPU installation instructions on the official PaddlePaddle website, then rerun the requirements command.

## 5. Download the pretrained models

Run this once while connected to the internet:

```bash
.venv312/bin/python scripts/download_models.py
```

This downloads and caches the DeBERTa rubric-entailment model, the MiniLM sentence-embedding model, and PaddleOCR detection/recognition models. Downloads can take a while and require several gigabytes of free disk space. They are not bundled in the ZIP. Do not stop the command while files are downloading; rerun it if an interrupted download leaves a model incomplete.

The Hugging Face cache is stored in the project’s `.model_cache/` folder. PaddleOCR stores its weights in its local user cache. The app uses these local cached weights for inference after setup.

## 6. Start the application

```bash
.venv312/bin/python -m streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. Open that address in a browser. To stop the app, return to the terminal and press `Ctrl+C`.

## 7. Evaluate an answer sheet

1. Choose **Evaluate answer** in the left sidebar.
2. Upload a JPG or PNG answer-sheet image.
3. Select **Extract text with OCR** and review the detected student ID, question, and answer. Correct the extracted fields if needed.
4. Confirm the question and inspect its faculty reference answer and rubric.
5. Select **Evaluate answer** to see preliminary rubric evidence, marks, and feedback.
6. Review the evidence and marks. Enter a faculty reviewer name before marking the report as faculty reviewed or downloading it.
7. Download the JSON report or CSV summaries if needed.

All marks are preliminary until reviewed by faculty. The supplied sample images are printed text; handwriting recognition is not promised.

## 8. Dataset files and custom faculty data

The app reads its default faculty questions and rubric from:

```text
data/questions.csv
data/marking_rubric.csv
```

The default data folder also contains the supplied sample images and `student_answers.csv` for the separate validation workflow. Live evaluation does not use the sample expected answers or expected marks.

To use another dataset, provide a folder containing `questions.csv` and `marking_rubric.csv` with the same columns as the supplied files. Set `DATA_DIR` when starting Streamlit:

```bash
DATA_DIR=/absolute/path/to/faculty_data .venv312/bin/python -m streamlit run app.py
```

In Fish shell, use:

```fish
env DATA_DIR=/absolute/path/to/faculty_data .venv312/bin/python -m streamlit run app.py
```

The separate **Dataset validation** page additionally needs `student_answers.csv` and the corresponding answer images. It is for checking the supplied benchmark, not for live grading.

## 9. Optional: run the supplied benchmark

With dependencies and model weights installed, run:

```bash
.venv312/bin/python tests/validate_pipeline.py
```

The benchmark uses the sample answer images and illustrative marks. Its results are a prototype check on this small dataset, not a guarantee of performance on other students or image conditions. Review the mismatches and faculty decisions manually.

## 10. Common issues

- **`case` syntax error while activating:** the Bash `activate` script was sourced from Fish. Use `source .venv312/bin/activate.fish` in Fish, or skip activation and call `.venv312/bin/python` directly.
- **`No matching distribution found for paddlepaddle`:** use 64-bit Python 3.12 and install the PaddlePaddle CPU wheel supported by your operating system, following PaddlePaddle’s platform-specific instructions.
- **`ModuleNotFoundError` for torch/Transformers/PaddleOCR:** package installation did not finish in this environment. Activate the correct `.venv312` environment or rerun the install command with `.venv312/bin/python -m pip`.
- **Model download stops or fails:** check internet access and free disk space, then run `scripts/download_models.py` again.
- **OCR backend warning:** the app may fall back to another installed local OCR backend if PaddleOCR cannot initialize. Check the displayed backend and verify the extracted text before scoring.
- **Wrong or missing question detection:** review the OCR question text and explicitly select the correct question before evaluating.

## Project layout

```text
app.py                         Streamlit application
requirements.txt               Python package requirements
scripts/download_models.py    Downloads model weights
src/                           OCR, data loading, scoring, and feedback code
tests/validate_pipeline.py     Offline sample benchmark
data/                          Default faculty questions, rubric, and samples
EXECUTION_GUIDE.md             This setup guide
```
