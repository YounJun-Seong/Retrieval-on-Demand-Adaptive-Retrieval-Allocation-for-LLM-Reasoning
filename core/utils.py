import json
import re
import string
from typing import Any

import spacy

try:
    _nlp = spacy.load("en_core_web_sm")
except OSError:
    _nlp = None

ENTITY_STOPWORDS = {
    "What", "Which", "Who", "Whose", "Whom",
    "When", "Where", "Why", "How",
    "The", "A", "An", "In", "On", "At",
    "By", "To", "From", "Of", "And", "Or",
}

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were",
    "of", "in", "on", "at", "to", "for", "it", "its",
    "this", "that", "and", "or", "but", "not",
}


def parse_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}


def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_key_entities(question: str, max_n: int = 6) -> list[str]:
    if _nlp is not None:
        doc = _nlp(question or "")
        ents = [ent.text for ent in doc.ents]
        if ents:
            uniq: list[str] = []
            for e in ents:
                if e not in uniq:
                    uniq.append(e)
            return uniq[:max_n]

    # fallback: capitalized noun heuristic
    ents = re.findall(r"\b[A-Z][a-zA-Z]+\b", question or "")
    uniq = []
    for e in ents:
        if e in ENTITY_STOPWORDS:
            continue
        if e not in uniq:
            uniq.append(e)
    return uniq[:max_n]


def entity_coverage(question: str, passages: list[dict[str, str]]) -> float:
    ents = extract_key_entities(question)
    if not ents:
        return 1.0
    blob = " ".join(
        f"{p.get('title', '')} {p.get('snippet', '')}" for p in passages
    ).lower()
    covered = 0
    for e in ents:
        pattern = rf"\b{re.escape(e.lower())}\b"
        if re.search(pattern, blob):
            covered += 1
    return covered / max(len(ents), 1)


def answer_in_passages(
    answer: str,
    passages: list[dict[str, str]],
    threshold: float = 0.5,
) -> bool:
    ans = normalize_answer(answer)
    if not ans:
        return False

    ans_tokens = set(ans.split()) - STOP_WORDS
    if not ans_tokens:
        return False

    blob = normalize_answer(
        " ".join(
            f"{p.get('title', '')} {p.get('snippet', '')}" for p in passages
        )
    )
    blob_tokens = set(blob.split())

    recall = len(ans_tokens & blob_tokens) / len(ans_tokens)
    return recall >= threshold


def is_answer_too_short(answer: str, min_tokens: int = 2) -> bool:
    if not answer:
        return True
    return len(normalize_answer(answer).split()) < min_tokens


def evidence_insufficient(
    question: str,
    passages: list[dict[str, str]],
    predicted_answer: str | None = None,
    coverage_threshold: float = 0.85,
    support_threshold: float = 0.5,
    min_answer_tokens: int = 2,
) -> bool:
    cov = entity_coverage(question, passages)
    if cov < coverage_threshold:
        return True

    if predicted_answer is not None:
        if not answer_in_passages(predicted_answer, passages, support_threshold):
            return True
        if is_answer_too_short(predicted_answer, min_answer_tokens):
            return True

    return False


def evidence_insufficient_no_coverage(
    question: str,
    passages: list[dict[str, str]],
    predicted_answer: str | None = None,
    support_threshold: float = 0.5,
    min_answer_tokens: int = 2,
) -> bool:
    if predicted_answer is not None:
        if not answer_in_passages(predicted_answer, passages, support_threshold):
            return True
        if is_answer_too_short(predicted_answer, min_answer_tokens):
            return True
    return False


def evidence_insufficient_no_support(
    question: str,
    passages: list[dict[str, str]],
    predicted_answer: str | None = None,
    coverage_threshold: float = 0.85,
    min_answer_tokens: int = 2,
) -> bool:
    cov = entity_coverage(question, passages)
    if cov < coverage_threshold:
        return True

    if predicted_answer is not None:
        if is_answer_too_short(predicted_answer, min_answer_tokens):
            return True

    return False
