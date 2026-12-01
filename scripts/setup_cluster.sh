#!/bin/bash
# Build the Python environment on the Yuca LOGIN node (it has internet; compute nodes do not).
# Run from the project folder on the cluster:   bash scripts/setup_cluster.sh
#
# Only the detection job runs on the cluster, so the environment is minimal: PyTorch built for
# the AMD MI210 GPUs (ROCm), transformers pinned to the version used locally, and the package.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
ROCM_INDEX="${ROCM_INDEX:-https://download.pytorch.org/whl/rocm7.2}"
# Newest torch that has a ROCm wheel. Pin it: uv searches extra indexes BEFORE --index-url (the
# opposite of pip), so an unpinned `torch` silently installs PyPI's NVIDIA/CUDA build instead.
TORCH="${TORCH:-torch==2.14.1+rocm7.2}"

rm -rf .venv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "$TORCH" \
    --index-url https://pypi.org/simple --extra-index-url "$ROCM_INDEX" \
    --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python "transformers==5.24.1" pillow numpy pyyaml
uv pip install --python .venv/bin/python -e . --no-deps
mkdir -p logs/slurm

.venv/bin/python - <<'PY'
import sys, torch, transformers
print("torch", torch.__version__, "| HIP", torch.version.hip, "| transformers", transformers.__version__)
if torch.version.hip is None:
    sys.exit("ERROR: this PyTorch is not a ROCm build, so it cannot use the AMD GPUs")
PY
echo "next: sbatch --account=<account> slurm/check_gpu.slurm"
