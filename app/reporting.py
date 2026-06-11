"""Report rendering for evaluation runs."""

from __future__ import annotations

from app.models import EvalRun


def render_markdown_report(run: EvalRun) -> str:
    """Render an evaluation run as Markdown."""

    lines: list[str] = [
        "# Evaluation Report",
        "",
        f"Run id: `{run.run_id}`",
        f"Created at: `{run.created_at.isoformat()}`",
        "",
        "## Summary",
        "",
        f"- Cases: {run.aggregate.total_cases}",
        f"- Passed: {run.aggregate.passed_cases}",
        f"- Pass rate: {run.aggregate.pass_rate:.1%}",
        f"- Mean accuracy: {run.aggregate.mean_accuracy:.3f}",
        f"- Mean faithfulness: {run.aggregate.mean_faithfulness:.3f}",
        f"- Total cost: ${run.aggregate.total_cost_usd:.6f}",
        f"- Mean latency: {run.aggregate.mean_latency_ms:.1f} ms",
        f"- p95 latency: {run.aggregate.p95_latency_ms:.1f} ms",
        "",
        "## Cases",
        "",
    ]
    for result in run.results:
        status = "PASS" if result.passed else "FAIL"
        lines.extend(
            [
                f"### {result.case_id} — {status}",
                "",
                f"Question: {result.question}",
                "",
                f"Accuracy: {result.accuracy.score:.3f} "
                f"({'pass' if result.accuracy.passed else 'fail'})",
                f"Faithfulness: {result.faithfulness.score:.3f} "
                f"({'pass' if result.faithfulness.passed else 'fail'})",
                f"Cost: ${result.cost.estimated_cost_usd:.6f} "
                f"({'pass' if result.cost.passed else 'fail'})",
                f"Latency: {result.latency.latency_ms:.1f} ms "
                f"({'pass' if result.latency.passed else 'fail'})",
                "",
                "Answer:",
                "",
                result.answer,
                "",
            ]
        )
    return "\n".join(lines)
