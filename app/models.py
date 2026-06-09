"""Typed contracts for the evaluation harness."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """One row from the golden evaluation dataset."""

    case_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    context: list[str] = Field(default_factory=list)
    expected_answer: str = Field(..., min_length=1)
    expected_facts: list[str] = Field(default_factory=list)
    candidate_answer: str | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AnswerRecord(BaseModel):
    """Answer and telemetry produced by a system under test."""

    case_id: str
    answer: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    provider_cost_usd: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricScore(BaseModel):
    """Individual metric score with explanation and pass/fail flag."""

    name: str
    score: float
    passed: bool
    threshold: float
    explanation: str


class CostScore(BaseModel):
    """Cost metric using dollars as the primary value."""

    estimated_cost_usd: float
    passed: bool
    threshold_usd: float
    prompt_tokens: int
    completion_tokens: int
    explanation: str


class LatencyScore(BaseModel):
    """Latency metric using milliseconds as the primary value."""

    latency_ms: float
    passed: bool
    threshold_ms: float
    explanation: str


class CaseResult(BaseModel):
    """Full result for one evaluated case."""

    case_id: str
    question: str
    answer: str
    accuracy: MetricScore
    faithfulness: MetricScore
    cost: CostScore
    latency: LatencyScore
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)


class AggregateMetrics(BaseModel):
    """Aggregate metrics across an evaluation run."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    mean_accuracy: float
    mean_faithfulness: float
    total_cost_usd: float
    mean_latency_ms: float
    p95_latency_ms: float


class EvalRun(BaseModel):
    """Complete evaluation run output."""

    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    provider: Literal["deterministic", "llm_judge"] = "deterministic"
    results: list[CaseResult]
    aggregate: AggregateMetrics
