#!/bin/bash
#SBATCH --job-name=lm
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/lm_%A_%a.out
#SBATCH --error=logs/lm_%A_%a.err

# CPU-only work (beam search); the GPU line only mirrors the partition the other jobs use.
# Drop it if Jarvis has a CPU partition. After `bash sbatch/lm_setup.sh`, from the project root:
#   sbatch --array=1-$(wc -l < lm_jobs.txt) sbatch/lm.sbatch
# Then: python lm_summary.py
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source sbatch/_env.sh

CACHE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" lm_jobs.txt)
TAG=$(basename "$CACHE" .npy)
mkdir -p results/lm
python -u lm_sweep.py "$CACHE" --out "results/lm/${TAG}.csv"
