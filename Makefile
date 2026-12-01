.PHONY: setup test lint check-data detect pipeline gate register release serve demo drift retrain up

PETFINDER_ZIP ?= data/raw/petfinder-adoption-prediction.zip

setup:
	uv sync --extra dev --extra ml --extra serve --python 3.12

test:
	uv run pytest -q

lint:
	uv run ruff check .

# PetFinder is Kaggle data (account + accepted rules), so it cannot be downloaded for you.
check-data:
	@test -f $(PETFINDER_ZIP) || { \
	  echo "Missing $(PETFINDER_ZIP)"; \
	  echo "Download petfinder-adoption-prediction.zip from"; \
	  echo "  https://www.kaggle.com/competitions/petfinder-adoption-prediction"; \
	  echo "(accept the competition rules first) and place it in data/raw/."; \
	  exit 1; }

# Find the dog's head in every PetFinder photo (slow: ~1 s/photo on a laptop GPU; the Yuca job
# array in slurm/detect.slurm does it in about an hour). Commits boxes/petfinder_head.json.
detect:
	uv run python -m petmatch.detect run --target head
	uv run python -m petmatch.detect merge --target head

# download -> extract -> validate -> baselines -> train -> embed -> evaluate -> index
pipeline: check-data
	uv run dvc repro

# fail if the evaluated model does not meet the quality gate
gate:
	uv run python -m petmatch.gate

# store the trained model in the MLflow registry (alias "production" only if the gate passes)
register:
	uv run python -m petmatch.register

# publish the trained model in models/ (what the Docker image serves); refuses stale artifacts
release:
	uv run python -m petmatch.release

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
