#!/usr/bin/env bash
# Build the command-line tools needed to *train* a new n-gram LM (only the person building LMs needs this;
# decoding with a finished LM only needs `envs/setup_lm_env.sh`). Linux / WSL only, after setup_lm_env.sh.
#
#   bash envs/build_lm_tools.sh
#
# Builds, inside the scratch clone of upstream that setup_lm_env.sh made (~/.cache/b2t/nejm-brain-to-text):
#   - SRILM 1.7.3 (ngram-count, ngram): n-gram counting, smoothing, entropy pruning
#   - Kaldi/OpenFst tools (arpa2fst, fsttablecompose, fstdeterminizestar, ...): ARPA -> TLG.fst
# Prints the PATH line that scripts/build_ngram.sh expects (it also sources this layout itself).
set -euo pipefail

BUILD_DIR="${B2T_LM_BUILD_DIR:-$HOME/.cache/b2t/nejm-brain-to-text}"
LM_DIR="$BUILD_DIR/language_model"
[ -d "$LM_DIR" ] || { echo "Missing $LM_DIR. Run envs/setup_lm_env.sh first."; exit 1; }
JOBS="${JOBS:-$(nproc)}"

# --- SRILM ---
SRILM="$LM_DIR/srilm-1.7.3"
if [ ! -x "$SRILM/bin/i686-m64/ngram-count" ]; then
  # MACHINE_TYPE given explicitly: SRILM's auto-detection script needs csh.
  # NO_TCL / lzma / iconv off: not needed and avoid extra -dev packages.
  make -C "$SRILM" SRILM="$SRILM" MACHINE_TYPE=i686-m64 MAKE_PIC=yes NO_TCL=1 \
       HAVE_LIBLZMA= World -j"$JOBS"
fi
"$SRILM/bin/i686-m64/ngram-count" -version | head -2

# --- Kaldi / OpenFst graph tools ---
X86="$LM_DIR/runtime/server/x86"
TOOLS_BUILD="$X86/build_tools"
TOOLS="arpa2fst fsttablecompose fstdeterminizestar fstminimizeencoded fstisstochastic fstaddselfloops"
if [ ! -x "$TOOLS_BUILD/kaldi/fstaddselfloops" ]; then
  CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "${B2T_LM_ENV:-b2txt25_lm}"   # for the conda zlib used by setup_lm_env.sh
  cmake -S "$X86" -B "$TOOLS_BUILD" -DZLIB_ROOT="$CONDA_PREFIX" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$TOOLS_BUILD" -j"$JOBS" --target $TOOLS
fi
OPENFST_BIN="$X86/fc_base/openfst-subbuild/openfst-populate-prefix/bin"
for t in $TOOLS; do test -x "$TOOLS_BUILD/kaldi/$t" || { echo "missing $t"; exit 1; }; done
test -x "$OPENFST_BIN/fstcompile"

echo "LM build tools OK."
echo "export PATH=\"$SRILM/bin/i686-m64:$TOOLS_BUILD/kaldi:$OPENFST_BIN:\$PATH\""
