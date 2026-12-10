#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=23:30:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

# Submit from the project root.
#   Short test:  LOSS=ce BATCHES=400 sbatch sbatch/train.sbatch
#   Full run:    LOSS=ce sbatch sbatch/train.sbatch      (and LOSS=ctc for the control)
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source sbatch/_env.sh
export PYTHONPATH="$HOME/b2t/nejm-brain-to-text:$PYTHONPATH"

LOSS=${LOSS:?set LOSS=ce or LOSS=ctc}
if [ -n "${BATCHES:-}" ]; then
    python -u train_ce.py --loss "$LOSS" --batches "$BATCHES" --out trained_models_test
else
    python -u train_ce.py --loss "$LOSS"
fi
