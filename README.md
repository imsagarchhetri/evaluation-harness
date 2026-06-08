# LLM Evaluation Harness

A production-grade evaluation harness for Language Models, RAG architectures, and agentic systems.

## Overview
This harness provides a deterministic, automated way to evaluate LLM and RAG outputs. It loads a golden JSONL dataset, reads or generates candidate answers, and scores each case across four key dimensions:
1. **Answer Accuracy**: Correctness against expected ground-truth answers.
2. **Faithfulness**: Grounding of the answer strictly to the retrieved context.
3. **Estimated Cost**: Tracking token consumption and pricing.
4. **Latency**: Monitoring system speed against SLAs.

It outputs structured JSON and Markdown reports detailing pass/fail reasons on a per-case basis, as well as aggregate metrics (pass rate, mean quality, total cost, mean latency, p95 latency).

## Features
- **Golden Dataset Driven**: Uses standardized JSONL evaluation datasets.
- **Deterministic Scoring**: Reliable, reproducible exact match, substring, and Regex checks for keyless environments.
- **Latency & Cost Guardrails**: Built-in thresholds to fail CI/CD if models become too slow or expensive.
- **CLI Reports**: Optimized for Continuous Integration pipelines (exits `1` on failure).
- **Dashboard**: Streamlit UI for visually exploring failures, diving into trace logs, and downloading reports.
- **Modular Design**: Defaults to keyless execution, with easy extension points for LLM-as-a-Judge logic.

## Quickstart (Local Keyless Mode)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

Run an evaluation pass on the sample dataset:
```bash
python -m scripts.run_eval --dataset data/golden.jsonl
```

Launch the visual dashboard:
```bash
streamlit run ui/streamlit_app.py
```

## CLI Usage (CI/CD Integration)

Generate structured reports for CI artifacts:
```bash
python -m scripts.run_eval \
  --dataset data/golden.jsonl \
  --json-out reports/eval.json \
  --markdown-out reports/eval.md
```
*Note: The CLI exits with code `1` when any individual case fails, enabling it to act as a deployment gate.*

## Dataset Format

The harness expects a JSONL file. Example row:
```json
{
  "case_id": "rag-hybrid-001",
  "question": "How does hybrid retrieval improve RAG quality?",
  "context": ["retrieved passage one", "retrieved passage two"],
  "expected_answer": "reference answer",
  "expected_facts": ["fact one", "fact two"],
  "candidate_answer": "answer produced by the system under test",
  "prompt_tokens": 540,
  "completion_tokens": 86,
  "latency_ms": 842
}
```

## Production Upgrades
When migrating to production, consider these established patterns built into the architecture:
- Replace static fixture answers with a live API invocation to your Agent/RAG service under test.
- Integrate LLM-as-a-Judge capabilities (e.g., via `litellm`) for nuanced semantic scoring.
- Store historical evaluation runs in a central PostgreSQL database.
- Expand metrics to include Retrieval-specific scoring (Recall@k, MRR, nDCG).
