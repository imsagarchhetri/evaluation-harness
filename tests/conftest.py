"""Shared test fixtures."""

from app.config import Settings
from app.models import EvalCase


def make_settings() -> Settings:
    """Return strict but usable test thresholds."""

    return Settings(
        accuracy_threshold=0.6,
        faithfulness_threshold=0.6,
        latency_threshold_ms=1000,
        cost_threshold_usd=0.01,
    )


def good_case() -> EvalCase:
    """Return a case with a grounded correct answer."""

    return EvalCase(
        case_id="good",
        question="How does hybrid retrieval help?",
        context=[
            "Hybrid retrieval combines dense semantic retrieval with sparse lexical retrieval.",
            "Dense search helps with paraphrases and sparse search helps with exact terms.",
        ],
        expected_answer="Hybrid retrieval combines semantic and lexical retrieval.",
        expected_facts=[
            "combines dense semantic retrieval with sparse lexical retrieval",
            "dense search helps with paraphrases",
            "sparse search helps with exact terms",
        ],
        candidate_answer=(
            "Hybrid retrieval combines dense semantic retrieval with sparse lexical retrieval. "
            "Dense search helps with paraphrases and sparse search helps with exact terms."
        ),
        prompt_tokens=500,
        completion_tokens=80,
        latency_ms=500,
    )
