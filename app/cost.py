"""Cost estimation utilities."""

from __future__ import annotations

from app.config import Settings
from app.models import AnswerRecord, CostScore


def estimate_cost_usd(answer: AnswerRecord, settings: Settings) -> float:
    """Estimate cost from token counts when provider cost is absent."""

    if answer.provider_cost_usd is not None:
        return answer.provider_cost_usd
    prompt_cost = (answer.prompt_tokens / 1000.0) * settings.prompt_cost_per_1k
    completion_cost = (answer.completion_tokens / 1000.0) * settings.completion_cost_per_1k
    return round(prompt_cost + completion_cost, 8)


def score_cost(answer: AnswerRecord, settings: Settings) -> CostScore:
    """Evaluate whether a case stayed within the cost budget."""

    cost = estimate_cost_usd(answer, settings)
    passed = cost <= settings.cost_threshold_usd
    return CostScore(
        estimated_cost_usd=cost,
        passed=passed,
        threshold_usd=settings.cost_threshold_usd,
        prompt_tokens=answer.prompt_tokens,
        completion_tokens=answer.completion_tokens,
        explanation=(
            f"Estimated ${cost:.6f} from {answer.prompt_tokens} prompt tokens and "
            f"{answer.completion_tokens} completion tokens."
        ),
    )
