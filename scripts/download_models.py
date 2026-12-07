"""Explicitly download/cache the pretrained models used by the local app.

Run this only when ready to use network bandwidth and disk space:
    python scripts/download_models.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".model_cache" / "huggingface"))
os.environ["MODEL_ALLOW_DOWNLOAD"] = "1"

from src.evaluator import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, load_embedding_model, load_nli_model  # noqa: E402
from src.ocr_extractor import _get_paddle_reader  # noqa: E402


def main() -> None:
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        raise SystemExit(
            f"Use Python 3.10–3.12 for this project; current interpreter is {sys.version.split()[0]}. "
            "Run .venv312/bin/python scripts/download_models.py."
        )
    print(f"Downloading language model: {DEFAULT_MODEL}")
    load_nli_model()
    print(f"Downloading sentence embedding model: {DEFAULT_EMBEDDING_MODEL}")
    load_embedding_model()
    print("Language and sentence embedding models cached.")
    print("Downloading PaddleOCR PP-OCRv6 medium models (detection + recognition).")
    _get_paddle_reader()
    print("OCR model cached.")
    print("Both model sets are ready. The app uses cached weights for inference.")


if __name__ == "__main__":
    main()
