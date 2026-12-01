#!/bin/bash
# Is the GPU visible to PyTorch, and does Grounding DINO load offline? (about a minute)
#   sbatch --account=curso06 slurm/check_gpu.slurm
#SBATCH --job-name=check-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x-%j.out

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "node: $(hostname)"; rocm-smi 2>/dev/null | head -12 || echo "(no rocm-smi on PATH)"
.venv/bin/python - <<'PY'
import time, torch
print("torch", torch.__version__, "| HIP", torch.version.hip, "| GPU available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| memory GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    x = torch.randn(2000, 2000, device="cuda"); print("matmul ok:", torch.isfinite((x @ x).sum()).item())
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
t = time.time()
name = "IDEA-Research/grounding-dino-tiny"
AutoProcessor.from_pretrained(name); AutoModelForZeroShotObjectDetection.from_pretrained(name)
print(f"Grounding DINO loaded offline in {time.time() - t:.0f}s")
PY
