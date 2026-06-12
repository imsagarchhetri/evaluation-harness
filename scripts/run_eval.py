"""Command-line evaluation runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.config import load_settings
from app.reporting import render_markdown_report
from app.runner import EvaluationRunner


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser."""

    parser = argparse.ArgumentParser(description="Run answer evaluation over a JSONL dataset.")
    parser.add_argument("--dataset", default="data/golden.jsonl")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--markdown-out", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run evaluation and print a summary."""

    args = build_parser().parse_args(argv)
    settings = load_settings()
    runner = EvaluationRunner(settings)
    run = runner.evaluate_jsonl(args.dataset)
    print(run.model_dump_json(indent=2))

    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(run.model_dump_json(indent=2), encoding="utf-8")

    if args.markdown_out:
        path = Path(args.markdown_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown_report(run), encoding="utf-8")

    return 0 if run.aggregate.passed_cases == run.aggregate.total_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
