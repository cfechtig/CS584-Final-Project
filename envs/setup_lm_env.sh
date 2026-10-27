#!/usr/bin/env bash
# Build the `b2txt25_lm` conda env (n-gram WFST decoder + OPT rescoring). Linux / WSL only.
#
# Prereqs (once, needs sudo):  sudo apt-get update && sudo apt-get install -y build-essential cmake
# Usage (from the repo root, inside Linux/WSL):  bash envs/setup_lm_env.sh
#
# Differences from upstream setup_lm.sh: the Kaldi extension is compiled in a scratch clone of the
# submodule's commit (keeps the submodule pristine and avoids building on a slow /mnt/c mount), and
# we add the few packages our scripts need.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_URL="https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text.git"
UPSTREAM_COMMIT="$(git -c safe.directory='*' -C "$REPO_ROOT/nejm-brain-to-text" rev-parse HEAD)"
BUILD_DIR="${B2T_LM_BUILD_DIR:-$HOME/.cache/b2t/nejm-brain-to-text}"
ENV_NAME="${B2T_LM_ENV:-b2txt25_lm}"

for tool in cmake gcc g++ make git; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. Run: sudo apt-get install -y build-essential cmake"; exit 1; }
done

CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
source "$CONDA_BASE/etc/profile.d/conda.sh"
if ! conda env list | grep -qE "^$ENV_NAME\s"; then
  conda create -n "$ENV_NAME" python=3.9 -y
fi
conda activate "$ENV_NAME"

pip install --upgrade pip
# upstream setup_lm.sh pins
pip install torch==1.13.1 redis==5.0.6 numpy==1.24.4 scipy==1.11.1 scikit-learn==1.6.1 tqdm==4.66.4 \
    g2p_en==2.1.0 omegaconf==2.3.0 huggingface-hub==0.23.4 transformers==4.40.0 tokenizers==0.19.1 \
    accelerate==0.33.0
# ours (b2t.metrics / scripts/evaluate.py; zstandard + punkt for scripts/lm_corpus.py)
pip install editdistance==0.8.1 pandas==2.2.3 zstandard==0.23.0
python -c "import nltk; nltk.download('punkt_tab', quiet=True)"
# 8-bit OPT (`ngram_decode.py --opt int8`). Upstream pins bitsandbytes 0.41.1 but never uses it, and that
# version can't find torch's pip-installed CUDA runtime. 0.43.1 works with torch 1.13 (cu117) given
# libcusparse and an LD_LIBRARY_PATH hook pointing at the pip-installed NVIDIA libs.
pip install bitsandbytes==0.43.1 nvidia-cusparse-cu11==11.7.4.91
SP="$(python -c 'import site; print(site.getsitepackages()[0])')"
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
cat > "$CONDA_PREFIX/etc/conda/activate.d/b2t_cuda_libs.sh" <<EOT
export LD_LIBRARY_PATH="$SP/nvidia/cuda_runtime/lib:$SP/nvidia/cublas/lib:$SP/nvidia/cusparse/lib:/usr/lib/wsl/lib:\${LD_LIBRARY_PATH:-}"
EOT
pip install -e "$REPO_ROOT"

if [ ! -d "$BUILD_DIR/.git" ]; then
  git clone "$UPSTREAM_URL" "$BUILD_DIR"
fi
git -C "$BUILD_DIR" fetch -q origin
git -C "$BUILD_DIR" checkout -q "$UPSTREAM_COMMIT"
cd "$BUILD_DIR/language_model/runtime/server/x86"
rm -rf build fc_base
# Kaldi needs zlib headers; take them from conda so no extra apt package (zlib1g-dev) is required.
conda install -y -c conda-forge zlib
CMAKE_ARGS="-DZLIB_ROOT=$CONDA_PREFIX" python setup.py install

python -c "import lm_decoder; print('lm_decoder OK')"
echo "Done. Activate with: conda activate $ENV_NAME"
