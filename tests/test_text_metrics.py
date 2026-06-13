"""Tests for text normalization and token metrics."""

from app.text import contains_fact, normalize_text, token_f1


def test_normalize_text_collapses_case_and_spaces() -> None:
    """Normalization should make simple fact matching stable."""

    assert normalize_text("  Hybrid   Search ") == "hybrid search"


def test_token_f1_rewards_overlap() -> None:
    """Token F1 should be high for similar answers and zero for no overlap."""

    assert token_f1("hybrid retrieval", "hybrid retrieval system") > 0.7
    assert token_f1("hybrid retrieval", "banana") == 0.0


def test_contains_fact_uses_normalized_substring() -> None:
    """Fact matching should ignore case and repeated whitespace."""

    assert contains_fact("Hybrid   retrieval combines dense search.", "hybrid retrieval")
