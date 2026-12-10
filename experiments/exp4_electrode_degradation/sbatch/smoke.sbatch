#!/bin/bash
#SBATCH --job-name=smoke
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/smoke_%j.out
#SBATCH --error=logs/smoke_%j.err

# Submit from the project root: sbatch sbatch/smoke.sbatch
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source sbatch/_env.sh

# Upstream repo's utils package, since the editable install hangs on GPFS
export PYTHONPATH="$HOME/b2t/nejm-brain-to-text:$PYTHONPATH"

python -u smoke.py
