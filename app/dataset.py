"""Dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.models import EvalCase


def load_jsonl(path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file."""

    resolved = Path(path)
    rows: list[EvalCase] = []
    for line_number, line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload: dict[str, Any] = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {resolved}:{line_number}: {exc}") from exc
        rows.append(EvalCase.model_validate(payload))
    return rows


def dump_jsonl(path: str | Path, cases: list[EvalCase]) -> None:
    """Write evaluation cases to JSONL."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    lines = [case.model_dump_json() for case in cases]
    resolved.write_text("\n".join(lines) + "\n", encoding="utf-8")
