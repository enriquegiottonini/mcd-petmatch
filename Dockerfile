# One image for both the pipeline (dvc repro) and the API. CPU only: the model is small,
# and Docker on macOS cannot reach the Apple GPU anyway.
FROM python:3.12-slim

ENV PETMATCH_ROOT=/app \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# Install dependencies first so this layer is cached when only source changes.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[ml,serve]" dvc

COPY params.yaml dvc.yaml ./

EXPOSE 8000
CMD ["uvicorn", "petmatch.serve:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
