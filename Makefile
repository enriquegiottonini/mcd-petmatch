.PHONY: setup test lint pipeline serve up

setup:
	uv sync --extra dev --extra ml --extra serve --python 3.12

test:
	uv run pytest -q

lint:
	uv run ruff check .

pipeline:
	uv run dvc repro

serve:
	uv run uvicorn petmatch.serve:build_app --factory --port 8000

up:
	docker compose up --build mlflow api
