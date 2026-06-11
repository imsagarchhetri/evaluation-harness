"""Evaluation runner that coordinates answer generation and metric scoring."""

from __future__ import annotations

from statistics import mean
from uuid import uuid4

from app.answers import AnswerProvider, EchoAnswerProvider, FixtureAnswerProvider
from app.config import Settings, load_settings
from app.cost import score_cost
from app.dataset import load_jsonl
from app.metrics import score_accuracy, score_faithfulness, score_latency
from app.models import AggregateMetrics, CaseResult, EvalCase, EvalRun


def percentile(values: list[float], pct: float) -> float:
    """Compute a nearest-rank percentile for small eval runs."""

    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def build_answer_provider(settings: Settings) -> AnswerProvider:
    """Create the configured answer provider."""

    if settings.answer_provider == "fixture":
        return FixtureAnswerProvider()
    if settings.answer_provider == "echo":
        return EchoAnswerProvider()
    raise ValueError(f"Unsupported answer provider: {settings.answer_provider}")


class EvaluationRunner:
    """Runs an evaluation suite and returns structured results."""

    def __init__(
        self,
        settings: Settings | None = None,
        answer_provider: AnswerProvider | None = None,
    ) -> None:
        """Create a runner with settings and an answer provider."""

        self.settings = settings or load_settings()
        self.answer_provider = answer_provider or build_answer_provider(self.settings)

    def evaluate_case(self, case: EvalCase) -> CaseResult:
        """Evaluate one case across accuracy, faithfulness, cost, and latency."""

        answer = self.answer_provider.answer(case)
        accuracy = score_accuracy(case, answer, self.settings)
        faithfulness = score_faithfulness(case, answer, self.settings)
        cost = score_cost(answer, self.settings)
        latency = score_latency(answer, self.settings)
        failure_reasons: list[str] = []
        if not accuracy.passed:
            failure_reasons.append("accuracy")
        if not faithfulness.passed:
            failure_reasons.append("faithfulness")
        if not cost.passed:
            failure_reasons.append("cost")
        if not latency.passed:
            failure_reasons.append("latency")
        return CaseResult(
            case_id=case.case_id,
            question=case.question,
            answer=answer.answer,
            accuracy=accuracy,
            faithfulness=faithfulness,
            cost=cost,
            latency=latency,
            passed=not failure_reasons,
            failure_reasons=failure_reasons,
        )

    def evaluate(self, cases: list[EvalCase]) -> EvalRun:
        """Evaluate a list of cases and aggregate metrics."""

        results = [self.evaluate_case(case) for case in cases]
        total_cases = len(results)
        passed_cases = sum(1 for result in results if result.passed)
        latencies = [result.latency.latency_ms for result in results]
        aggregate = AggregateMetrics(
            total_cases=total_cases,
            passed_cases=passed_cases,
            pass_rate=0.0 if total_cases == 0 else passed_cases / total_cases,
            mean_accuracy=0.0 if total_cases == 0 else mean(result.accuracy.score for result in results),
            mean_faithfulness=(
                0.0 if total_cases == 0 else mean(result.faithfulness.score for result in results)
            ),
            total_cost_usd=round(sum(result.cost.estimated_cost_usd for result in results), 8),
            mean_latency_ms=0.0 if not latencies else mean(latencies),
            p95_latency_ms=percentile(latencies, 95),
        )
        return EvalRun(
            run_id=str(uuid4()),
            provider=self.settings.evaluator_provider,
            results=results,
            aggregate=aggregate,
        )

    def evaluate_jsonl(self, path: str) -> EvalRun:
        """Load and evaluate a JSONL dataset."""

        return self.evaluate(load_jsonl(path))
