# petmatch: lost-dog re-identification

Given a photo of a dog, rank the photos in a gallery by how likely they show **the same
individual dog**. This is not breed classification: most dogs in Mexico are mixed breed, so the
system compares individual appearance via image embeddings.

Demo: upload a photo of a dog, then the same dog in dim light, with noise or blur, and check
that the right dog still comes back first.

> Status: scaffold. Data pipeline, metrics, perturbations, index and API are in place and
> unit-tested. The embedding model is a pretrained backbone; fine-tuning is the next step.

## Data

[DogFaceNet](https://zenodo.org/records/12578449) (Zenodo, CC-BY-4.0): aligned 224x224 dog faces,
1,393 individual dogs, about 8.4k photos. The pipeline downloads only
`DogFaceNet_224resized.zip` (about 76 MB) and the official class-split files, and verifies their
md5 checksums. Data is versioned with DVC and never committed to Git.

## Quick start

```bash
make setup          # uv sync with dev, ml and serve extras
make test           # unit tests (no model download, no GPU)
make pipeline       # dvc repro: download -> extract -> report -> split -> embed -> evaluate -> index
make serve          # API on http://localhost:8000/docs
```

With Docker:

```bash
docker compose --profile pipeline up --build pipeline   # run the pipeline
docker compose up --build mlflow api                     # MLflow on :5000, API on :8000
```

## How it is evaluated

- Dogs, not photos, are split into train and test, so test dogs are never seen in training
  (open-set, like a real lost dog).
- Every test photo is a query against all the other test photos (leave-one-out).
- Metrics: Recall@1/5/10 and mAP.
- Robustness table: the query is perturbed (low light, overexposure, noise, blur, rotation,
  heavy JPEG) while the gallery stays clean.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | model name, gallery size, search counter |
| `POST /search` | multipart `file` (+ optional `k`): top-k look-alike dogs with cosine scores |
| `POST /gallery` | multipart `file` + `dog_id`: add a photo to the gallery |

## Layout

```
src/petmatch/   data, splits, embed, metrics, perturb, index, evaluate, serve
tests/          unit tests using synthetic embeddings and a fake embedder
params.yaml     all pipeline settings
dvc.yaml        pipeline stages
Dockerfile, compose.yaml
```

## MLOps stages covered

| Stage | Where |
|---|---|
| Data versioning and pipeline | `dvc.yaml`, `params.yaml` |
| Experiment tracking | MLflow, logged in `evaluate.py` |
| CI | `.github/workflows/ci.yml` (lint, tests, Docker build) |
| Containers | `Dockerfile`, `compose.yaml` |
| Serving | `src/petmatch/serve.py` |
| Monitoring, retraining | planned |

## Privacy

Do not commit photos of other people's pets. `data/` and `artifacts/` are git-ignored.
Matches are suggestions with scores, not proof of identity.
