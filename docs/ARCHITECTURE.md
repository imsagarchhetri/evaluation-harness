# Architecture

The harness is built around a simple evaluation pipeline:

```mermaid
flowchart TD
    Dataset["Golden JSONL dataset"] --> Cases["EvalCase models"]
    Cases --> Answers["AnswerProvider"]
    Answers --> Metrics["Accuracy/Faithfulness/Cost/Latency metrics"]
    Metrics --> Gates["Threshold gates"]
    Gates --> Results["CaseResult list"]
    Results --> Aggregate["AggregateMetrics"]
    Aggregate --> Reports["JSON + Markdown + Streamlit UI"]
```

## Golden Dataset

The golden dataset defines what should be tested. Each row includes:

- `case_id`
- `question`
- retrieved `context`
- `expected_answer`
- `expected_facts`
- `candidate_answer`
- token usage
- latency

This format lets you evaluate stored answers from any system, not just code in
this repository.

## Answer Provider

The answer provider is the adapter for the system under test.

Current providers:

- `fixture`: read `candidate_answer` from the dataset.
- `echo`: naive baseline that answers with the first context passage.

Production providers can call:

- a RAG API
- an agent endpoint
- a local function
- a batch output file
- a model gateway

## Metrics

The harness scores four dimensions:

### Accuracy

Accuracy measures whether the answer matches expected facts and the reference
answer. The deterministic metric blends:

- token F1 between expected answer and candidate answer
- expected fact coverage

### Faithfulness

Faithfulness measures whether answer claims are supported by retrieved context.
The deterministic metric rewards expected facts that appear in both answer and
context, and penalizes unsupported answer wording.

### Cost

Cost is estimated from prompt and completion tokens:

```text
cost = prompt_tokens / 1000 * prompt_rate
     + completion_tokens / 1000 * completion_rate
```

If a provider reports exact cost, that can override the estimate.

### Latency

Latency is measured in milliseconds and checked against a threshold.

## Pass/Fail Gates

Each metric has a threshold. A case passes only if all four dimensions pass.

This is deliberate. A cheap, fast answer that is unfaithful should fail. A
faithful answer that is too slow for production should also fail.

## Reports

The harness produces:

- structured JSON for automation
- Markdown for human review
- Streamlit tables and expandable case details

## Production Additions

For a mature evaluation platform, add:

- persistent run storage
- dataset versioning
- prompt/model version tags
- commit SHA tags
- human ratings
- LLM judge audit samples
- dashboards over time
- CI status checks
