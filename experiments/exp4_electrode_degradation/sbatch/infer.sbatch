#!/bin/bash
#SBATCH --job-name=infer
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/infer_%j.out
#SBATCH --error=logs/infer_%j.err

# Submit from the project root. Clean baseline:
#   sbatch sbatch/infer.sbatch
# Degraded run:
#   N=64 SEL=clustered ARRAY=2 sbatch sbatch/infer.sbatch
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source sbatch/_env.sh
export PYTHONPATH="$HOME/b2t/nejm-brain-to-text:$PYTHONPATH"

N=${N:-0}
SEL=${SEL:-random}
FAIL=${FAIL:-kill}
SEED=${SEED:-0}
ARRAY=${ARRAY:-}
if [ -n "$ARRAY" ]; then
    ARRAY_ARG=(--array_id "$ARRAY")
    TAG=${TAG:-${FAIL}_${SEL}_n${N}_a${ARRAY}}
else
    ARRAY_ARG=()
    TAG=${TAG:-${FAIL}_${SEL}_n${N}_s${SEED}}
fi

python -u run_inference.py --out "cache/${TAG}.npy" \
    --n_affected "$N" --selection "$SEL" --failure "$FAIL" --seed "$SEED" "${ARRAY_ARG[@]}"
