"""LLM/RAG evaluation harness package.

The package is organized around a simple production loop:

1. load a golden dataset
2. obtain or read candidate answers
3. score accuracy, faithfulness, cost, and latency
4. classify pass/fail with thresholds
5. produce human-readable and machine-readable reports
"""
