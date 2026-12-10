#!/bin/bash
#SBATCH --job-name=align
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/align_%j.out
#SBATCH --error=logs/align_%j.err

# Submit from the project root: sbatch sbatch/align.sbatch
# Writes per-frame CE targets to ~/b2t/alignments/<session>/data_<split>.hdf5
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source sbatch/_env.sh
export PYTHONPATH="$HOME/b2t/nejm-brain-to-text:$PYTHONPATH"

python -u CE_alignment.py
