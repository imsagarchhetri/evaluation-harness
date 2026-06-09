"""Deterministic evaluation metrics for accuracy and faithfulness."""

from __future__ import annotations

from app.config import Settings
from app.models import AnswerRecord, EvalCase, LatencyScore, MetricScore
from app.text import fact_match_score, fact_matches, normalize_text, token_f1, tokenize


def score_accuracy(case: EvalCase, answer: AnswerRecord, settings: Settings) -> MetricScore:
    """Score answer accuracy against expected answer and expected facts.

    The deterministic metric blends token F1 with expected-fact coverage. It is
    intentionally transparent and cheap. Production teams can add an LLM judge
    on top, but this baseline is excellent for CI regression checks.
    """

    f1 = token_f1(case.expected_answer, answer.answer)
    if case.expected_facts:
        fact_scores = [fact_match_score(answer.answer, fact) for fact in case.expected_facts]
        fact_coverage = sum(fact_scores) / len(fact_scores)
    else:
        fact_coverage = f1
    score = round(0.45 * f1 + 0.55 * fact_coverage, 4)
    passed = score >= settings.accuracy_threshold
    return MetricScore(
        name="accuracy",
        score=score,
        passed=passed,
        threshold=settings.accuracy_threshold,
        explanation=(
            f"Token F1={f1:.3f}; expected fact coverage={fact_coverage:.3f}. "
            "Score blends both so exact expected facts matter more than wording."
        ),
    )


def _context_token_set(context: list[str]) -> set[str]:
    """Return a token set for all retrieved context text."""

    tokens: set[str] = set()
    for passage in context:
        tokens.update(tokenize(passage))
    return tokens


def _unsupported_claim_penalty(answer_text: str, context: list[str]) -> float:
    """Estimate unsupported wording using context token coverage."""

    answer_tokens = [token for token in tokenize(answer_text) if len(token) > 3]
    if not answer_tokens:
        return 0.0
    context_tokens = _context_token_set(context)
    unsupported = [token for token in answer_tokens if token not in context_tokens]
    return len(unsupported) / len(answer_tokens)


def score_faithfulness(case: EvalCase, answer: AnswerRecord, settings: Settings) -> MetricScore:
    """Score whether answer content is supported by retrieved context."""

    context_text = normalize_text(" ".join(case.context))
    if not context_text:
        return MetricScore(
            name="faithfulness",
            score=0.0,
            passed=False,
            threshold=settings.faithfulness_threshold,
            explanation="No retrieved context was provided, so support cannot be established.",
        )

    supported_facts = 0
    checked_facts = case.expected_facts or [case.expected_answer]
    for fact in checked_facts:
        if fact_matches(context_text, fact) and fact_matches(answer.answer, fact):
            supported_facts += 1

    fact_support = supported_facts / len(checked_facts)
    unsupported_penalty = _unsupported_claim_penalty(answer.answer, case.context)
    score = round(max(0.0, 0.8 * fact_support + 0.2 * (1.0 - unsupported_penalty)), 4)
    passed = score >= settings.faithfulness_threshold
    return MetricScore(
        name="faithfulness",
        score=score,
        passed=passed,
        threshold=settings.faithfulness_threshold,
        explanation=(
            f"Supported fact ratio={fact_support:.3f}; unsupported token penalty="
            f"{unsupported_penalty:.3f}. The score rewards facts present in both answer and context."
        ),
    )


def score_latency(answer: AnswerRecord, settings: Settings) -> LatencyScore:
    """Evaluate latency against a threshold."""

    passed = answer.latency_ms <= settings.latency_threshold_ms
    return LatencyScore(
        latency_ms=answer.latency_ms,
        passed=passed,
        threshold_ms=settings.latency_threshold_ms,
        explanation=f"Observed latency {answer.latency_ms:.1f} ms.",
    )
