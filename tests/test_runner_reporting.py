"""Tests for runner aggregation and report rendering."""

from app.models import EvalCase
from app.reporting import render_markdown_report
from app.runner import EvaluationRunner
from tests.conftest import good_case, make_settings


def test_runner_marks_bad_case_failed() -> None:
    """A wrong unsupported answer should fail accuracy or faithfulness."""

    bad = EvalCase(
        case_id="bad",
        question="Which extension stores vectors in Postgres?",
        context=["pgvector stores vector embeddings in PostgreSQL."],
        expected_answer="pgvector stores vector embeddings in PostgreSQL.",
        expected_facts=["pgvector stores vector embeddings"],
        candidate_answer="Redis is the PostgreSQL vector extension.",
        prompt_tokens=200,
        completion_tokens=20,
        latency_ms=100,
    )
    run = EvaluationRunner(make_settings()).evaluate([good_case(), bad])

    assert run.aggregate.total_cases == 2
    assert run.aggregate.passed_cases == 1
    assert run.aggregate.pass_rate == 0.5
    assert run.results[1].failure_reasons


def test_markdown_report_contains_summary_and_cases() -> None:
    """Markdown reports should be readable artifacts."""

    run = EvaluationRunner(make_settings()).evaluate([good_case()])
    markdown = render_markdown_report(run)

    assert "# Evaluation Report" in markdown
    assert "## Summary" in markdown
    assert "good" in markdown
