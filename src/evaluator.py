"""Rubric evaluation using local pretrained natural-language inference."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_nli_model(model_name: str | None = None) -> tuple[Any, Any, Any, str]:
    """Load and cache the local NLI model; first use downloads weights if needed."""
    name = model_name or os.environ.get("NLI_MODEL_NAME", DEFAULT_MODEL)
    cache_dir = os.environ.get("HF_HOME") or str(Path(__file__).resolve().parents[1] / ".model_cache" / "huggingface")
    os.environ.setdefault("HF_HOME", cache_dir)
    allow_download = os.environ.get("MODEL_ALLOW_DOWNLOAD", "0").strip() == "1"
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not torch.cuda.is_available():
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", min(os.cpu_count() or 1, 8))))

    # Pass the resolved snapshot directory when it is already cached. This also
    # avoids Hub metadata lookups in offline environments with newer Transformers.
    repo_cache = Path(cache_dir) / f"models--{name.replace('/', '--')}"
    ref_file = repo_cache / "refs" / "main"
    snapshot = repo_cache / "snapshots" / ref_file.read_text(encoding="utf-8").strip() if ref_file.is_file() else None
    model_source = str(snapshot) if snapshot and (snapshot / "config.json").is_file() else name

    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        cache_dir=cache_dir,
        local_files_only=not allow_download,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        cache_dir=cache_dir,
        local_files_only=not allow_download,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, torch, device


@lru_cache(maxsize=1)
def load_embedding_model(model_name: str | None = None) -> tuple[Any, Any, Any, str]:
    """Load cached MiniLM weights for sentence-level semantic similarity."""
    name = model_name or os.environ.get("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL)
    cache_dir = os.environ.get("HF_HOME") or str(Path(__file__).resolve().parents[1] / ".model_cache" / "huggingface")
    os.environ.setdefault("HF_HOME", cache_dir)
    allow_download = os.environ.get("MODEL_ALLOW_DOWNLOAD", "0").strip() == "1"
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", min(os.cpu_count() or 1, 8))))

    repo_cache = Path(cache_dir) / f"models--{name.replace('/', '--')}"
    ref_file = repo_cache / "refs" / "main"
    snapshot = repo_cache / "snapshots" / ref_file.read_text(encoding="utf-8").strip() if ref_file.is_file() else None
    model_source = str(snapshot) if snapshot and (snapshot / "config.json").is_file() else name
    tokenizer = AutoTokenizer.from_pretrained(model_source, cache_dir=cache_dir, local_files_only=not allow_download)
    model = AutoModel.from_pretrained(model_source, cache_dir=cache_dir, local_files_only=not allow_download)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, torch, device


def _sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]
    return parts or [normalized]


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "by", "for", "from",
    "in", "into", "is", "it", "of", "on", "or", "such", "that", "the", "this",
    "to", "with",
}
_NEGATIONS = {"no", "not", "never", "neither", "nor", "without", "cannot", "doesnt", "isnt", "wasnt"}
_IRREGULAR = {
    "analyses": "analysis", "analysing": "analyze", "better": "good", "children": "child",
    "data": "data", "does": "do", "identifies": "identify", "includes": "include",
    "is": "be", "labelled": "label", "labeled": "label", "people": "person",
    "processes": "process", "removes": "remove", "sentences": "sentence",
    "splits": "split", "units": "unit", "uses": "use", "words": "word",
}


def _lemma(token: str) -> str:
    if token in _IRREGULAR:
        return _IRREGULAR[token]
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        stem = token[:-3]
        return stem[:-1] if len(stem) > 3 and stem[-1] == stem[-2] else stem
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def preprocess_answer(text: str) -> dict[str, Any]:
    """Return an explainable cleaned form, preserving negation words."""
    normalized = re.sub(r"[^\w\s'-]", " ", str(text or "").lower())
    tokens = [_lemma(token) for token in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", normalized)]
    kept = [token for token in tokens if token not in _STOPWORDS or token in _NEGATIONS]
    return {"cleaned_text": " ".join(kept), "tokens": kept}


def _tfidf_cosine(left: str, right: str) -> float:
    """Dependency-free TF-IDF cosine score for an answer/reference pair."""
    import math
    documents = [preprocess_answer(left)["tokens"], preprocess_answer(right)["tokens"]]
    if not documents[0] or not documents[1]:
        return 0.0
    document_frequency: dict[str, int] = {}
    for document in documents:
        for term in set(document):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    vectors: list[dict[str, float]] = []
    for document in documents:
        counts: dict[str, int] = {}
        for term in document:
            counts[term] = counts.get(term, 0) + 1
        vectors.append({
            term: (1.0 + math.log(count))
            * (math.log((1 + len(documents)) / (1 + document_frequency[term])) + 1.0)
            for term, count in counts.items()
        })
    common = set(vectors[0]) & set(vectors[1])
    dot = sum(vectors[0][term] * vectors[1][term] for term in common)
    norm_left = sum(value * value for value in vectors[0].values()) ** 0.5
    norm_right = sum(value * value for value in vectors[1].values()) ** 0.5
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0.0


def _embedding_similarities(
    texts: list[str],
    tokenizer: Any,
    model: Any,
    torch: Any,
    device: str,
) -> list[list[float]]:
    """Encode short texts using MiniLM mean pooling and return cosine scores."""
    if not texts:
        return []
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
        vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
        matrix = vectors @ vectors.T
    return matrix.detach().cpu().tolist()


def _question_topics(question: str, reference_answer: str, answer: str) -> list[str]:
    topic = re.sub(
        r"^(?:what\s+(?:is|are|does)|define|explain|describe)\s+(?:a|an|the)?\s*",
        "", str(question or "").strip().rstrip("?"), flags=re.IGNORECASE,
    ).strip()
    topic = re.sub(r"\s+", " ", topic) or "the topic"
    abbreviations = re.findall(r"\b[A-Z]{2,8}\b", f"{question} {reference_answer}")
    aliases = list(dict.fromkeys(abbreviations))
    if answer:
        aliases.sort(key=lambda alias: alias not in answer)
    return list(dict.fromkeys([*aliases, topic]))


_THIRD_PERSON_VERBS = {
    "understand": "understands", "understanding": "understands",
    "interpret": "interprets", "interpreting": "interprets",
    "process": "processes", "processing": "processes",
    "split": "splits", "splitting": "splits",
    "divide": "divides", "dividing": "divides",
    "improve": "improves", "improving": "improves",
    "remove": "removes", "removing": "removes",
    "filter": "filters", "filtering": "filters",
    "normalize": "normalizes", "normalizing": "normalizes",
    "normalise": "normalises", "normalising": "normalises",
    "resize": "resizes", "resizing": "resizes",
    "extract": "extracts", "extracting": "extracts",
    "predict": "predicts", "predicting": "predicts",
    "identify": "identifies", "identifying": "identifies",
    "correct": "corrects", "correcting": "corrects",
    "handle": "handles", "handling": "handles",
}


def _concept_claim(topic: str, concept: str) -> str:
    """Turn a rubric fragment into a topic-specific factual NLI hypothesis."""
    clean = re.sub(r"\s+", " ", re.sub(r"\s*/\s*", " or ", concept.strip()))
    if clean.lower() == "noise removal":
        return f"{topic} removes noise."
    if clean.lower() == "identifying":
        return f"{topic} identifies relevant information."
    if clean.lower() == "correcting or handling":
        return f"{topic} corrects or handles errors."
    first, _, remainder = clean.partition(" ")
    verb = _THIRD_PERSON_VERBS.get(first.lower())
    if verb and remainder:
        return f"{topic} {verb} {remainder}."
    return f"{topic} involves {clean}."


_CONCEPT_ALIASES = {
    "artificial intelligence / ai": ["artificial intelligence", "ai"],
    "understand human language": ["understand human language", "comprehend human language", "understand language", "comprehend language"],
    "interpret language": ["interpret language", "interpreting language"],
    "process human language": ["process human language", "processing human language"],
    "splitting text": ["splitting text", "split text", "divide text", "dividing text", "separate text", "break text"],
    "smaller units": ["smaller units", "small units", "small pieces", "smaller tokens"],
    "noise removal": ["noise removal", "remove noise", "removing noise", "denoise"],
    "normalization": ["normalization", "normalisation", "standardization", "standardisation"],
    "extract features": ["extract features", "feature extraction", "derive features"],
    "labelled data": ["labelled data", "labeled data", "examples with known answers"],
    "predict outputs": ["predict outputs", "predict results", "predict outcomes"],
    "unseen / new inputs": ["unseen inputs", "new inputs", "unseen examples", "new examples"],
    "duplicate records": ["duplicate records", "duplicates", "repeated records"],
    "incorrect values / inconsistencies": ["incorrect values", "wrong values", "inaccurate values", "inconsistencies"],
    "emotions": ["emotions", "feelings"],
    "dividing an image": ["dividing an image", "divide an image", "segmenting an image", "separating an image"],
    "meaningful regions": ["meaningful regions", "meaningful areas", "semantically meaningful regions"],
    "identify objects": ["identify objects", "detect objects", "recognize objects"],
    "positive / negative / neutral sentiment": [
        "positive sentiment", "negative sentiment", "neutral sentiment",
        "positive opinion", "negative opinion", "neutral opinion",
        "positive or negative opinion", "positive or negative sentiment",
        "sentiment polarity",
    ],
}


def _lexical_evidence(answer: str, concept: str) -> str:
    sentences = _sentences(answer)
    aliases = _CONCEPT_ALIASES.get(concept.lower(), [])
    if not aliases:
        aliases = [part.strip() for part in concept.split("/") if part.strip()]
    for sentence in sentences:
        tokens = {_lemma(token) for token in re.findall(r"[a-z0-9]+", sentence.lower())}
        for alias in aliases:
            needed = {_lemma(token) for token in re.findall(r"[a-z0-9]+", alias.lower())}
            if needed and needed <= tokens:
                return sentence
    return ""


def _label_indices(model: Any) -> dict[str, int]:
    raw = getattr(model.config, "id2label", {}) or {}
    mapping: dict[str, int] = {}
    for index, label in raw.items():
        label = str(label).lower()
        if "entail" in label:
            mapping["entailment"] = int(index)
        elif "neutral" in label:
            mapping["neutral"] = int(index)
        elif "contrad" in label:
            mapping["contradiction"] = int(index)
    # The selected model card documents this label order if a config lacks labels.
    return mapping or {"entailment": 0, "neutral": 1, "contradiction": 2}


def evaluate_answer(
    answer_text: str,
    rubric_points: list[dict[str, Any]],
    *,
    question_text: str = "",
    reference_answer: str = "",
    model_bundle: tuple[Any, Any, Any, str] | None = None,
    embedding_bundle: tuple[Any, Any, Any, str] | None = None,
    entailment_threshold: float | None = None,
    decision_margin: float | None = None,
) -> dict[str, Any]:
    """Score rubric concepts with cleaned text, synonym evidence, and NLI.

    TF-IDF similarity is diagnostic only. Marks are based on rubric concepts
    and sentence-level evidence; all decisions remain preliminary.
    """
    if not str(answer_text or "").strip():
        raise ValueError("Answer text is empty. Enter or correct the OCR answer before evaluation.")
    if not rubric_points:
        raise ValueError("No rubric points were supplied for this question.")

    tokenizer, model, torch, device = model_bundle or load_nli_model()
    embedding_tokenizer, embedding_model, embedding_torch, embedding_device = embedding_bundle or load_embedding_model()
    threshold = float(entailment_threshold if entailment_threshold is not None else os.environ.get("NLI_ENTAILMENT_THRESHOLD", "0.60"))
    margin = float(decision_margin if decision_margin is not None else os.environ.get("NLI_DECISION_MARGIN", "0.08"))
    partial_threshold = float(os.environ.get("NLI_PARTIAL_ENTAILMENT_THRESHOLD", "0.35"))
    partial_embedding_threshold = float(os.environ.get("CONCEPT_PARTIAL_EMBEDDING_THRESHOLD", "0.55"))
    sentences = _sentences(answer_text)
    topics = _question_topics(question_text, reference_answer, answer_text)
    topic = topics[0] if topics else "the topic"

    pairs: list[tuple[str, str]] = []
    pair_meta: list[tuple[int, int, str]] = []
    claims: list[str] = []
    for point_index, point in enumerate(rubric_points):
        concept = str(point.get("concept_or_expected_point", "")).strip()
        claim = _concept_claim(topic, concept)
        claims.append(claim)
        aliases = _CONCEPT_ALIASES.get(concept.lower(), [])
        hypotheses = [claim]
        hypotheses.extend(_concept_claim(topic, alias) for alias in aliases if alias.lower() != concept.lower())
        hypotheses = list(dict.fromkeys(hypotheses))
        for sentence_index, sentence in enumerate(sentences):
            for hypothesis in hypotheses:
                # NLI models expect (premise, hypothesis); answer is premise.
                pairs.append((sentence, hypothesis))
                pair_meta.append((point_index, sentence_index, hypothesis))

    probabilities: list[list[float]] = []
    batch_size = int(os.environ.get("NLI_BATCH_SIZE", "32"))
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        encoded = tokenizer(
            [premise for premise, _ in batch],
            [hypothesis for _, hypothesis in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits
            batch_probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
        probabilities.extend(batch_probs)

    reference_pair = [str(answer_text), str(reference_answer)] if reference_answer else [str(answer_text)]
    unique_texts = list(dict.fromkeys([*(part for pair in pairs for part in pair), *reference_pair]))
    embedding_matrix = _embedding_similarities(
        unique_texts, embedding_tokenizer, embedding_model, embedding_torch, embedding_device
    )
    embedding_index = {text: index for index, text in enumerate(unique_texts)}
    reference_embedding_similarity = (
        float(embedding_matrix[embedding_index[str(answer_text)]][embedding_index[str(reference_answer)]])
        if reference_answer else 0.0
    )
    tfidf_similarity = _tfidf_cosine(answer_text, reference_answer)
    off_topic = bool(reference_answer) and (
        reference_embedding_similarity < float(os.environ.get("MIN_REFERENCE_EMBEDDING_SIMILARITY", "0.40"))
        and tfidf_similarity < float(os.environ.get("MIN_REFERENCE_TFIDF_SIMILARITY", "0.15"))
    )

    label_index = _label_indices(model)
    by_point: list[list[tuple[float, float, float, float, str, str]]] = [[] for _ in rubric_points]
    for meta, scores in zip(pair_meta, probabilities):
        point_index, sentence_index, hypothesis = meta
        entailment = float(scores[label_index["entailment"]])
        neutral = float(scores[label_index["neutral"]])
        contradiction = float(scores[label_index["contradiction"]])
        premise = sentences[sentence_index]
        similarity = float(embedding_matrix[embedding_index[premise]][embedding_index[hypothesis]])
        by_point[point_index].append((entailment, neutral, contradiction, similarity, premise, hypothesis))

    results: list[dict[str, Any]] = []
    for point, candidates in zip(rubric_points, by_point):
        best = max(candidates, key=lambda item: item[0])
        entailment, neutral, contradiction, embedding_similarity, evidence, hypothesis = best
        concept = str(point["concept_or_expected_point"])
        lexical_sentence = _lexical_evidence(answer_text, concept)
        # A directly stated concept or curated synonym is strong explainable
        # evidence. Negation in that same sentence blocks automatic credit.
        lexical_negated = bool(lexical_sentence) and bool(
            re.search(r"\b(?:not|never|no|without|cannot|isn't|doesn't|wasn't)\b", lexical_sentence, re.I)
        )
        lexical_match = bool(lexical_sentence) and not lexical_negated
        semantic_match = (
            embedding_similarity >= float(os.environ.get("CONCEPT_EMBEDDING_THRESHOLD", "0.58"))
            and contradiction < max(entailment, neutral) + margin
            and entailment >= 0.25
        )
        covered = (entailment >= threshold and entailment >= max(neutral, contradiction) + margin) or lexical_match or semantic_match
        partial = (
            not lexical_negated
            and entailment >= partial_threshold
            and entailment >= max(neutral, contradiction) + margin
            and embedding_similarity >= partial_embedding_threshold
        )
        if off_topic:
            status = "off-topic — review"
            awarded = 0.0
            evidence_out = evidence
        elif contradiction > max(entailment, neutral) + margin:
            status = "possible contradiction"
            awarded = 0.0
            evidence_out = evidence
        elif covered:
            status = "covered"
            awarded = float(point["marks"])
            evidence_out = lexical_sentence or evidence
        elif partial:
            status = "partial evidence"
            awarded = float(point["marks"]) * 0.5
            evidence_out = evidence
        elif entailment >= threshold - margin or abs(entailment - neutral) < margin:
            status = "needs review"
            awarded = 0.0
            evidence_out = evidence
        else:
            status = "not identified"
            awarded = 0.0
            evidence_out = ""
        results.append({
            "concept": str(point["concept_or_expected_point"]),
            "available_marks": float(point["marks"]),
            "marks_awarded": awarded,
            "status": status,
            "evidence": evidence_out,
            "entailment_score": entailment,
            "neutral_score": neutral,
            "contradiction_score": contradiction,
            "embedding_similarity": embedding_similarity,
            "hypothesis": hypothesis,
            "lexical_match": lexical_match,
            "lexical_evidence": lexical_sentence,
        })

    return {
        "concepts": results,
        "preliminary_marks": sum(row["marks_awarded"] for row in results),
        "answer_sentence_count": len(sentences),
        "preprocessed_answer": preprocess_answer(answer_text),
        "tfidf_similarity": tfidf_similarity,
        "reference_embedding_similarity": reference_embedding_similarity,
        "off_topic": off_topic,
        "model_name": os.environ.get("NLI_MODEL_NAME", DEFAULT_MODEL),
        "embedding_model_name": os.environ.get("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL),
        "threshold": threshold,
        "decision_margin": margin,
        "device": f"NLI: {device}; embeddings: {embedding_device}",
    }
