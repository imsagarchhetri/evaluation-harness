"""Tests for JSONL dataset loading."""

from pathlib import Path

from app.dataset import dump_jsonl, load_jsonl
from tests.conftest import good_case


def test_load_and_dump_jsonl_round_trip(tmp_path: Path) -> None:
    """Eval cases should round-trip through JSONL."""

    path = tmp_path / "cases.jsonl"
    dump_jsonl(path, [good_case()])
    cases = load_jsonl(path)

    assert len(cases) == 1
    assert cases[0].case_id == "good"
