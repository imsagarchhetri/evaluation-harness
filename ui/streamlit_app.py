"""Streamlit dashboard for the evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import streamlit as st

from app.config import Settings, load_settings
from app.dataset import load_jsonl
from app.reporting import render_markdown_report
from app.runner import EvaluationRunner

st.set_page_config(
    page_title="LLM Evaluation Harness",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _settings_from_sidebar(base: Settings) -> Settings:
    """Render sidebar threshold controls."""

    st.sidebar.header("Thresholds")
    accuracy = st.sidebar.slider("Accuracy threshold", 0.0, 1.0, base.accuracy_threshold, 0.01)
    faithfulness = st.sidebar.slider(
        "Faithfulness threshold",
        0.0,
        1.0,
        base.faithfulness_threshold,
        0.01,
    )
    latency = st.sidebar.number_input(
        "Latency threshold ms",
        min_value=1.0,
        max_value=60000.0,
        value=float(base.latency_threshold_ms),
    )
    cost = st.sidebar.number_input(
        "Cost threshold USD",
        min_value=0.0,
        max_value=10.0,
        value=float(base.cost_threshold_usd),
        step=0.001,
        format="%.4f",
    )
    answer_provider = st.sidebar.selectbox(
        "Answer provider",
        ["fixture", "echo"],
        index=0 if base.answer_provider == "fixture" else 1,
    )
    return base.with_overrides(
        accuracy_threshold=accuracy,
        faithfulness_threshold=faithfulness,
        latency_threshold_ms=latency,
        cost_threshold_usd=cost,
        answer_provider=answer_provider,
    )


def _summary_metrics(payload: dict[str, Any]) -> None:
    """Render aggregate metrics."""

    aggregate = payload["aggregate"]
    cols = st.columns(6)
    cols[0].metric("Cases", aggregate["total_cases"])
    cols[1].metric("Pass rate", f"{aggregate['pass_rate']:.0%}")
    cols[2].metric("Accuracy", f"{aggregate['mean_accuracy']:.3f}")
    cols[3].metric("Faithfulness", f"{aggregate['mean_faithfulness']:.3f}")
    cols[4].metric("Cost", f"${aggregate['total_cost_usd']:.4f}")
    cols[5].metric("p95 latency", f"{aggregate['p95_latency_ms']:.0f} ms")


def _case_table(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Prepare case rows for Streamlit display."""

    rows: list[dict[str, Any]] = []
    for result in payload["results"]:
        rows.append(
            {
                "case_id": result["case_id"],
                "passed": result["passed"],
                "accuracy": round(result["accuracy"]["score"], 4),
                "faithfulness": round(result["faithfulness"]["score"], 4),
                "cost_usd": round(result["cost"]["estimated_cost_usd"], 6),
                "latency_ms": round(result["latency"]["latency_ms"], 1),
                "failures": ", ".join(result["failure_reasons"]),
            }
        )
    return rows


def main() -> None:
    """Render the evaluation dashboard."""

    base = load_settings()
    settings = _settings_from_sidebar(base)

    st.title("LLM Evaluation Harness")
    st.caption("Accuracy, faithfulness, cost, and latency regression checks")

    source = st.radio("Dataset source", ["Bundled sample", "Upload JSONL"], horizontal=True)
    dataset_path = "data/golden.jsonl"
    uploaded = None
    if source == "Upload JSONL":
        uploaded = st.file_uploader("Upload evaluation JSONL", type=["jsonl"])

    run_clicked = st.button("Run evaluation", type="primary")
    if not run_clicked:
        st.info("Ready.")
        return

    try:
        if uploaded is not None:
            with NamedTemporaryFile("wb", delete=False, suffix=".jsonl") as tmp:
                tmp.write(uploaded.getvalue())
                dataset_path = tmp.name
        cases = load_jsonl(dataset_path)
        runner = EvaluationRunner(settings)
        run = runner.evaluate(cases)
    except Exception as exc:
        st.error(f"Evaluation failed: {exc}")
        st.stop()

    payload = run.model_dump(mode="json")
    _summary_metrics(payload)

    table_tab, detail_tab, report_tab, json_tab = st.tabs(["Cases", "Details", "Report", "JSON"])

    with table_tab:
        st.dataframe(_case_table(payload), use_container_width=True, hide_index=True)

    with detail_tab:
        for result in run.results:
            status = "PASS" if result.passed else "FAIL"
            with st.expander(f"{result.case_id} · {status}", expanded=not result.passed):
                st.write(result.question)
                st.write(result.answer)
                st.write(result.accuracy.explanation)
                st.write(result.faithfulness.explanation)
                st.write(result.cost.explanation)
                st.write(result.latency.explanation)

    with report_tab:
        markdown = render_markdown_report(run)
        st.download_button(
            "Download Markdown report",
            markdown,
            file_name="evaluation-report.md",
            mime="text/markdown",
        )
        st.markdown(markdown)

    with json_tab:
        json_text = json.dumps(payload, indent=2)
        st.download_button(
            "Download JSON",
            json_text,
            file_name="evaluation-run.json",
            mime="application/json",
        )
        st.json(payload)

    if uploaded is not None:
        Path(dataset_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
