#!/usr/bin/env bash
# Build the `b2txt25` conda env (RNN inference, evaluation, most experiment code). Any OS.
# Usage from the repo root:  bash envs/setup_rnn_env.sh     (Windows: run in Git Bash, or run the same
# commands by hand). Pins follow upstream setup.sh; pick the torch wheel matching your CUDA
# (https://pytorch.org/get-started/locally/), or drop --index-url for CPU/macOS.
set -euo pipefail

ENV_NAME="${B2T_RNN_ENV:-b2txt25}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda env list | grep -qE "^$ENV_NAME\s" || conda create -n "$ENV_NAME" python=3.10 -y
conda activate "$ENV_NAME"

python -m pip install --upgrade pip
python -m pip install torch --index-url "$TORCH_INDEX"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python -m pip install -r "$REPO_ROOT/envs/requirements-rnn.txt"
python -m pip install -e "$REPO_ROOT"
python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python ($ENV_NAME)"   # notebooks use this kernel
# LaTeX for the reports (proposal/, midterm/): Tectonic is a self-contained engine that fetches only the
# packages a document needs (first build needs internet) and runs BibTeX itself. Any OS.
conda install -n "$ENV_NAME" -c conda-forge tectonic=0.17.0 -y
tectonic --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
