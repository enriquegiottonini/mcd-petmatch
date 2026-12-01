.PHONY: setup test lint pipeline gate register serve demo drift retrain up

setup:
	uv sync --extra dev --extra ml --extra serve --python 3.12

test:
	uv run pytest -q

lint:
	uv run ruff check .

# download -> extract -> validate -> baselines -> train -> embed -> evaluate -> index
pipeline:
	uv run dvc repro

# fail if the evaluated model does not meet the quality gate
gate:
	uv run python -m petmatch.gate

# store the trained model in the MLflow registry (alias "production" only if the gate passes)
register:
	uv run python -m petmatch.register

serve:
	uv run uvicorn petmatch.serve:build_app --factory --port 8000

# query a running API with held-out photos, clean and degraded
demo:
	uv run python scripts/demo.py --url http://localhost:8000

# compare recent traffic with the reference; exit code 2 means "retraining recommended"
drift:
	uv run python -m petmatch.drift

# retrain, re-evaluate and rebuild the gallery, then re-check the gate and re-register
retrain:
	uv run dvc repro --force --downstream train
	uv run python -m petmatch.gate
	uv run python -m petmatch.register

up:
	docker compose up --build mlflow api prometheus
