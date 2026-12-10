#!/bin/bash
# Sourced by every job script. ACTIVATES ONLY — never installs.
set -euo pipefail

module purge
module load python/3.11.10
module load cuda12.8/toolkit/12.8.1 || module load cuda/12.8 || true
unset PYTHONHOME

if [ -z "${CUDA_HOME:-}" ]; then
    NVCC_BIN=$(which nvcc 2>/dev/null || true)
    [ -n "$NVCC_BIN" ] && export CUDA_HOME=$(dirname "$(dirname "$NVCC_BIN")")
fi
echo "CUDA_HOME=${CUDA_HOME:-<unset>}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

if [ ! -d "venv" ]; then
    echo "ERROR: venv/ not found. Run './sbatch/setup_venv.sh' on the login node first." >&2
    exit 1
fi
source venv/bin/activate

# Keep big caches inside the project, not in $HOME (home quota is small).
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
mkdir -p "$HF_HOME"

mkdir -p logs results
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
