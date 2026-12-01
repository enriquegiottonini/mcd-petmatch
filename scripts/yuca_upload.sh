#!/bin/bash
# Upload to the Yuca cluster ONLY what the PetFinder detection job needs:
#   - the code and config (src/, pyproject.toml, params.yaml, slurm/, scripts/)
#   - the PetFinder photo list and the ~21k photos in it (0.6 GB, not the 2 GB zip)
#   - the Grounding DINO weights (compute nodes have no internet), and nothing else from
#     the Hugging Face cache.
# PetFinder is Kaggle competition data: it goes to the user's own cluster account only.
#
#   bash scripts/yuca_upload.sh            # needs the ssh alias `yuca` (see the yuca-acarus skill)
set -euo pipefail

REMOTE="${YUCA_HOST:-yuca}"
DIR="${YUCA_DIR:-mcd-petmatch}"
cd "$(dirname "$0")/.."

PHOTOS="$(mktemp)"
trap 'rm -f "$PHOTOS"' EXIT
python3 - > "$PHOTOS" <<'PY'
import json
for rel in sorted(set(json.load(open("data/processed/petfinder_index.json"))["paths"])):
    print(rel)
PY
echo "photos: $(wc -l < "$PHOTOS")"

MODEL=models--IDEA-Research--grounding-dino-tiny
ssh "$REMOTE" "mkdir -p '$DIR/data/interim/petfinder' '$DIR/data/processed' '$DIR/logs/slurm' ~/.cache/huggingface/hub"

echo "== code and config"
rsync -azR --exclude __pycache__ ./src ./pyproject.toml ./README.md ./params.yaml ./slurm ./scripts \
    "$REMOTE:$DIR/"
echo "== photo list"
rsync -az data/processed/petfinder_index.json "$REMOTE:$DIR/data/processed/"
echo "== photos"
rsync -az --files-from="$PHOTOS" data/interim/petfinder/ "$REMOTE:$DIR/data/interim/petfinder/"
echo "== Grounding DINO weights (links resolved)"
rsync -azL "$HOME/.cache/huggingface/hub/$MODEL/" "$REMOTE:.cache/huggingface/hub/$MODEL/"
echo "uploaded to $REMOTE:~/$DIR"
