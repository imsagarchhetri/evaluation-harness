"""Answer providers used by the harness."""

from __future__ import annotations

from time import perf_counter
from typing import Protocol

from app.models import AnswerRecord, EvalCase


class AnswerProvider(Protocol):
    """Protocol for systems that produce answers for eval cases."""

    def answer(self, case: EvalCase) -> AnswerRecord:
        """Return an answer and telemetry for one eval case."""


class FixtureAnswerProvider:
    """Reads candidate answers and telemetry directly from the dataset."""

    def answer(self, case: EvalCase) -> AnswerRecord:
        """Return the case's candidate answer."""

        if case.candidate_answer is None:
            raise ValueError(f"Case {case.case_id} has no candidate_answer.")
        return AnswerRecord(
            case_id=case.case_id,
            answer=case.candidate_answer,
            prompt_tokens=case.prompt_tokens,
            completion_tokens=case.completion_tokens,
            latency_ms=case.latency_ms or 0.0,
            metadata={"provider": "fixture"},
        )


class EchoAnswerProvider:
    """Simple baseline provider for smoke tests and demonstrations."""

    def answer(self, case: EvalCase) -> AnswerRecord:
        """Return the first context paragraph as a naive answer."""

        started = perf_counter()
        answer = case.context[0] if case.context else case.question
        latency_ms = (perf_counter() - started) * 1000
        return AnswerRecord(
            case_id=case.case_id,
            answer=answer,
            prompt_tokens=len(case.question.split()) + sum(len(item.split()) for item in case.context),
            completion_tokens=len(answer.split()),
            latency_ms=latency_ms,
            metadata={"provider": "echo"},
        )
