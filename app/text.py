"""Text utilities for deterministic evaluation metrics."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_'-]*")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase word-like units."""

    return [token.lower() for token in TOKEN_RE.findall(text)]


def normalize_text(text: str) -> str:
    """Lowercase text and collapse whitespace for matching."""

    return re.sub(r"\s+", " ", text.lower()).strip()


def token_f1(reference: str, candidate: str) -> float:
    """Compute bag-of-words token F1 between reference and candidate."""

    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0

    ref_counts: dict[str, int] = {}
    cand_counts: dict[str, int] = {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    for token in cand_tokens:
        cand_counts[token] = cand_counts.get(token, 0) + 1

    overlap = sum(min(ref_counts[token], cand_counts.get(token, 0)) for token in ref_counts)
    if overlap == 0:
        return 0.0
    precision = overlap / len(cand_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def contains_fact(text: str, fact: str) -> bool:
    """Return whether a fact string is present with normalization."""

    return normalize_text(fact) in normalize_text(text)


def fact_match_score(text: str, fact: str) -> float:
    """Return a soft fact-match score between text and a target fact.

    Exact substring matches receive `1.0`. Otherwise the function falls back to
    token F1, which gives deterministic credit for close paraphrases while still
    being transparent enough for CI.
    """

    if contains_fact(text, fact):
        return 1.0
    return token_f1(fact, text)


def fact_matches(text: str, fact: str, threshold: float = 0.72) -> bool:
    """Return whether text supports a fact under a deterministic soft threshold."""

    return fact_match_score(text, fact) >= threshold
