#!/bin/bash
# Detect the dog's head in every PetFinder photo, as a job array: SLURM runs the chunks in
# parallel on separate GPUs. It is a thin wrapper around the SAME command used locally:
#     python -m petmatch.detect run --target head --chunk I --n-chunks N
#
#   mkdir -p logs/slurm
#   sbatch --account=curso06 --array=0-7%4 --exclude=amdgpu-hpc-01,amdgpu-hpc-03 \
#          --export=ALL,N_CHUNKS=8 slurm/detect.slurm
# (hpc-01 and hpc-03 hung on the first photo while hpc-04 ran at 0.13 s/photo; see the log of the job)
#   sbatch --account=curso06 --array=0 --export=ALL,N_CHUNKS=1,LIMIT=50,OUT=data/interim/petfinder_boxes/test slurm/detect.slurm   # test
# (%4 = at most 4 chunks at once: the per-user GPU quota). Re-submitting resumes each chunk.
#SBATCH --job-name=detect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-7%4
#SBATCH --output=logs/slurm/%x-%A_%a.out

set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
: "${N_CHUNKS:?pass --export=ALL,N_CHUNKS=<array size>}"
TARGET="${TARGET:-head}"
OUT="${OUT:-data/interim/petfinder_boxes/${TARGET}}"   # tests pass OUT=.../test

echo "node: $(hostname) | chunk ${SLURM_ARRAY_TASK_ID:-0} of ${N_CHUNKS} | target ${TARGET}"
echo "commit/params: $(md5sum params.yaml | cut -c1-8) | start: $(date -Is)"
.venv/bin/python -m petmatch.detect run --target "$TARGET" \
    --chunk "${SLURM_ARRAY_TASK_ID:-0}" --n-chunks "$N_CHUNKS" --out "$OUT" ${LIMIT:+--limit "$LIMIT"}
echo "end: $(date -Is)"
