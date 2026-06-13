"""Tests for quality, cost, and latency metrics."""

from app.answers import FixtureAnswerProvider
from app.cost import score_cost
from app.metrics import score_accuracy, score_faithfulness, score_latency
from tests.conftest import good_case, make_settings


def test_fixture_answer_provider_reads_candidate_answer() -> None:
    """Fixture provider should convert dataset answers into answer records."""

    case = good_case()
    record = FixtureAnswerProvider().answer(case)

    assert record.answer == case.candidate_answer
    assert record.prompt_tokens == 500


def test_accuracy_and_faithfulness_pass_for_good_case() -> None:
    """A grounded answer should pass quality gates."""

    case = good_case()
    settings = make_settings()
    answer = FixtureAnswerProvider().answer(case)

    assert score_accuracy(case, answer, settings).passed
    assert score_faithfulness(case, answer, settings).passed


def test_cost_and_latency_gates() -> None:
    """Cost and latency should be thresholded independently."""

    case = good_case()
    settings = make_settings()
    answer = FixtureAnswerProvider().answer(case)

    assert score_cost(answer, settings).passed
    assert score_latency(answer, settings).passed

    slow_answer = answer.model_copy(update={"latency_ms": 2000.0})
    assert not score_latency(slow_answer, settings).passed
