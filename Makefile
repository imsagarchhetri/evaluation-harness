.PHONY: install test lint typecheck run ui docker

install:
	python3.11 -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip
	. .venv/bin/activate && pip install -r requirements.txt -r requirements-dev.txt

test:
	pytest

lint:
	ruff check .

typecheck:
	mypy app scripts tests

run:
	python -m scripts.run_eval --dataset data/golden.jsonl

ui:
	streamlit run ui/streamlit_app.py

docker:
	docker compose up --build
