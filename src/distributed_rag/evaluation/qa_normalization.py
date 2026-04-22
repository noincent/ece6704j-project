from __future__ import annotations

import re
from dataclasses import dataclass

from distributed_rag.utils.text import exact_match_score, f1_score, normalize_answer

ANSWER_MARKER_RE = re.compile(r"\banswer\s*:\s*", re.IGNORECASE)
LEADING_PHRASE_RE = re.compile(
    r"^(?:the answer is|answer is|it is|he is|she is|they are)\s+",
    re.IGNORECASE,
)
CONTEXT_CONTINUATION_RE = re.compile(r"(?i)\b(?:context|question)\s*:")


@dataclass(frozen=True)
class QAScoreDetails:
    raw_exact_match: float
    raw_f1: float
    normalized_predicted_answer: str
    normalized_exact_match: float
    normalized_f1: float
    answer_extraction_method: str
    qa_error_bucket: str


def _compact_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_outer_punctuation(text: str) -> str:
    text = text.strip(" \t\r\n\"'`*")
    if text.endswith((".", "!", "?")) and text.count(".") <= 1:
        text = text[:-1].rstrip()
    return text


def _first_answer_span(text: str) -> tuple[str, str]:
    match = ANSWER_MARKER_RE.search(text)
    if not match:
        return text, "none"

    span = text[match.end() :]
    next_marker = ANSWER_MARKER_RE.search(span)
    if next_marker:
        span = span[: next_marker.start()]
    if "\n" in span:
        span = span.split("\n", 1)[0]
    context_match = CONTEXT_CONTINUATION_RE.search(span)
    if context_match:
        span = span[: context_match.start()]
    return span, "answer_marker"


def extract_answer(prediction: str, gold_answer: str) -> tuple[str, str]:
    """Extract a conservative answer span without oracle substring matching."""
    text = prediction.strip()
    if not text:
        return "", "empty"

    span, method = _first_answer_span(text)
    span = _compact_whitespace(span)

    stripped = LEADING_PHRASE_RE.sub("", span, count=1).strip()
    if stripped != span:
        span = stripped
        method = "leading_phrase" if method == "none" else f"{method}+leading_phrase"

    normalized_gold = normalize_answer(gold_answer)
    if normalized_gold in {"yes", "no"}:
        yes_no = re.match(r"(?i)^\s*(yes|no)\b", span)
        if yes_no:
            return yes_no.group(1).lower(), (
                "yes_no" if method == "none" else f"{method}+yes_no"
            )

    if method != "none":
        sentence_end = re.search(r"(?<=[.!?])\s+", span)
        if sentence_end:
            span = span[: sentence_end.end()].strip()

    return _strip_outer_punctuation(span), method


def classify_qa_output(
    *,
    prediction: str,
    gold_answer: str,
    extracted_answer: str,
    raw_exact_match: float,
    raw_f1: float,
    normalized_exact_match: float,
    normalized_f1: float,
    extraction_method: str,
) -> str:
    if not prediction.strip():
        return "empty_prediction"
    if raw_exact_match == 1.0:
        return "raw_exact_match"

    normalized_gold = normalize_answer(gold_answer)
    normalized_prediction = normalize_answer(prediction)

    looks_contexty = (
        prediction.strip().lower().startswith("context:")
        or prediction.count("[") >= 2
        or len(prediction.split()) > 80
    )
    if looks_contexty and normalized_f1 <= raw_f1:
        return "copied_context_or_bad_generation"

    if normalized_gold in {"yes", "no"} and extraction_method.endswith("yes_no"):
        return "yes_no_verbose"

    if normalized_f1 > raw_f1:
        return "format_extracted_improved"

    if normalized_gold and normalized_gold in normalized_prediction:
        return "gold_embedded_verbose"

    if raw_f1 > 0 or normalized_f1 > 0:
        return "partial_or_overgenerated"

    return "clearly_wrong_no_overlap"


def score_prediction(prediction: str, gold_answer: str) -> QAScoreDetails:
    raw_em = exact_match_score(prediction, gold_answer)
    raw_f1 = f1_score(prediction, gold_answer)
    extracted, method = extract_answer(prediction, gold_answer)
    normalized_em = exact_match_score(extracted, gold_answer)
    normalized_f1 = f1_score(extracted, gold_answer)
    bucket = classify_qa_output(
        prediction=prediction,
        gold_answer=gold_answer,
        extracted_answer=extracted,
        raw_exact_match=raw_em,
        raw_f1=raw_f1,
        normalized_exact_match=normalized_em,
        normalized_f1=normalized_f1,
        extraction_method=method,
    )
    return QAScoreDetails(
        raw_exact_match=raw_em,
        raw_f1=raw_f1,
        normalized_predicted_answer=extracted,
        normalized_exact_match=normalized_em,
        normalized_f1=normalized_f1,
        answer_extraction_method=method,
        qa_error_bucket=bucket,
    )
