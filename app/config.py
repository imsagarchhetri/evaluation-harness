"""Environment configuration for the evaluation harness."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any, Literal

from dotenv import load_dotenv

EvaluatorProvider = Literal["deterministic", "llm_judge"]
AnswerProvider = Literal["fixture", "echo"]


def _float_env(name: str, default: float) -> float:
    """Read a floating point setting with fallback."""

    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _provider_env(name: str, default: str, allowed: set[str]) -> str:
    """Read a provider setting and constrain it to known values."""

    value = os.getenv(name, default).strip().lower()
    return value if value in allowed else default


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings."""

    app_env: str = "local"
    log_level: str = "INFO"
    evaluator_provider: EvaluatorProvider = "deterministic"
    answer_provider: AnswerProvider = "fixture"
    judge_model: str = "openai/gpt-4o-mini"
    llm_model: str = "openai/gpt-4o-mini"
    accuracy_threshold: float = 0.70
    faithfulness_threshold: float = 0.75
    latency_threshold_ms: float = 2500.0
    cost_threshold_usd: float = 0.02
    prompt_cost_per_1k: float = 0.00015
    completion_cost_per_1k: float = 0.00060

    def with_overrides(self, **overrides: Any) -> Settings:
        """Return a settings copy with selected fields changed."""

        return replace(self, **overrides)


def load_settings(load_env_file: bool = True) -> Settings:
    """Load settings from `.env` and environment variables."""

    if load_env_file:
        load_dotenv()

    return Settings(
        app_env=os.getenv("APP_ENV", "local"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        evaluator_provider=_provider_env(
            "EVALUATOR_PROVIDER",
            "deterministic",
            {"deterministic", "llm_judge"},
        ),  # type: ignore[arg-type]
        answer_provider=_provider_env(
            "ANSWER_PROVIDER",
            "fixture",
            {"fixture", "echo"},
        ),  # type: ignore[arg-type]
        judge_model=os.getenv("JUDGE_MODEL", "openai/gpt-4o-mini"),
        llm_model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
        accuracy_threshold=_float_env("ACCURACY_THRESHOLD", 0.70),
        faithfulness_threshold=_float_env("FAITHFULNESS_THRESHOLD", 0.75),
        latency_threshold_ms=_float_env("LATENCY_THRESHOLD_MS", 2500.0),
        cost_threshold_usd=_float_env("COST_THRESHOLD_USD", 0.02),
        prompt_cost_per_1k=_float_env("PROMPT_COST_PER_1K", 0.00015),
        completion_cost_per_1k=_float_env("COMPLETION_COST_PER_1K", 0.00060),
    )
