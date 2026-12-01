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

# Bake the pretrained backbone into the image so the container never needs internet.
# Keep BASE_MODEL equal to model.name in params.yaml (tests/test_release.py checks it).
ARG BASE_MODEL=facebook/dinov2-small
RUN python -c "import sys; from transformers import AutoImageProcessor, AutoModel; \
AutoImageProcessor.from_pretrained(sys.argv[1]); AutoModel.from_pretrained(sys.argv[1])" "$BASE_MODEL"

# ... and the head detector the app uses to crop every uploaded photo (the model was trained on
# head crops). Keep CROP_MODEL equal to crop.model in params.yaml (tests/test_release.py checks).
ARG CROP_MODEL=IDEA-Research/grounding-dino-tiny
RUN python -c "import sys; from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor; \
AutoProcessor.from_pretrained(sys.argv[1]); \
AutoModelForZeroShotObjectDetection.from_pretrained(sys.argv[1])" "$CROP_MODEL"

COPY params.yaml dvc.yaml ./

# The released model (see `make release`): the image serves it with no mounts and no training.
COPY models ./models
ENV CHECKPOINT_PATH=/app/models/model.pt \
    GALLERY_PATH=/app/models/gallery.npz

EXPOSE 8000
CMD ["uvicorn", "petmatch.serve:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
