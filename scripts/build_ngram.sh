#!/usr/bin/env bash
# LM step 2: normalized text -> pruned n-gram -> TLG.fst decoding graph, using upstream's recipe
# (language_model/examples/speech/s0/run.sh: build_lm.sh -> prepare_dict_ctc.sh -> ctc_compile_dict_token.sh
#  -> make_tlg.sh), split into stages so one unpruned LM can be pruned at several thresholds.
#
#   bash scripts/build_ngram.sh NAME ORDER PRUNE CORPUS_FILE...
#   bash scripts/build_ngram.sh owt2_3gram_clean 3 1e-8 ~/.cache/b2t/lm_build/owt2/buckets/0{0..4}.txt
#
# Output: $B2T_NGRAM_DIR/NAME/{TLG.fst,words.txt,build.json}  (default data/ngram_lms/, see b2t/paths.py),
# usable as `scripts/ngram_decode.py --lm NAME`. Work files (ARPA, counts) stay in $B2T_LM_WORK.
# Env: Linux/WSL, after envs/setup_lm_env.sh and envs/build_lm_tools.sh.
set -euo pipefail

[ $# -ge 4 ] || { sed -n '2,12p' "$0"; exit 1; }
NAME=$1; ORDER=$2; PRUNE=$3; shift 3; CORPUS=("$@")

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S0="${B2T_LM_BUILD_DIR:-$HOME/.cache/b2t/nejm-brain-to-text}/language_model/examples/speech/s0"
WORK="${B2T_LM_WORK:-$HOME/.cache/b2t/lm_build}"
OUT_ROOT="${B2T_NGRAM_DIR:-$REPO_ROOT/nejm-brain-to-text/data/ngram_lms}"
SIL_PROB="${SIL_PROB:-0.9}"   # 0.9 reproduces upstream's openwebtext_1gram_lm_sil TLG exactly
X86="$S0/../../../runtime/server/x86"
export PATH="$S0/../../../srilm-1.7.3/bin/i686-m64:$X86/build_tools/kaldi:$X86/fc_base/openfst-subbuild/openfst-populate-prefix/bin:$PATH"
command -v ngram-count >/dev/null && command -v arpa2fst >/dev/null || { echo "Run envs/build_lm_tools.sh first"; exit 1; }
cd "$S0"   # upstream scripts use paths relative to s0/
log() { echo "[$(date +%T)] $*"; }

# 1. lexicon + T.fst/L.fst (depend only on the dictionary and silence probability; built once)
LANG_DIR="$WORK/lang_sil$SIL_PROB"
if [ ! -f "$LANG_DIR/lang_phn/L.fst" ]; then
  log "building T.fst and L.fst (sil_prob $SIL_PROB)"
  mkdir -p "$LANG_DIR/lm"
  python local/remove_stress_marker.py dict.txt "$LANG_DIR/lm/dict"
  local/prepare_dict_ctc.sh "$LANG_DIR/lm" "$LANG_DIR/dict_phn" 1 0
  tools/fst/ctc_compile_dict_token.sh --dict-type phn --sil-prob "$SIL_PROB" \
      "$LANG_DIR/dict_phn" "$LANG_DIR/lang_phn_tmp" "$LANG_DIR/lang_phn"
fi
awk '{print $1}' "$LANG_DIR/lm/dict" | uniq > "$LANG_DIR/lm/lexicons.txt"

# 2. unpruned LM, cached per (corpus, order). Same SRILM flags as upstream local/build_lm.sh.
CORPUS_ID=$(for f in "${CORPUS[@]}"; do echo "$(basename "$(dirname "$f")")/$(basename "$f") $(stat -c %s "$f")"; done \
            | md5sum | cut -c1-10)
LMW="$WORK/lm_${ORDER}gram_$CORPUS_ID"
mkdir -p "$LMW"
if [ ! -f "$LMW/lm_orig.arpa" ]; then
  printf '%s\n' "${CORPUS[@]}" > "$LMW/corpus_files.txt"
  log "counting ${ORDER}-grams over $(cat "${CORPUS[@]}" | wc -w) words"
  cat "${CORPUS[@]}" | /usr/bin/time -v ngram-count -order "$ORDER" \
      -gt1min 0 -gt2min 1 -gt3min 1 -gt4min 1 -gt5min 1 -gt6min 1 \
      -unk -map-unk "<unk>" -limit-vocab -vocab "$LANG_DIR/lm/lexicons.txt" \
      -text - -lm "$LMW/lm_orig.arpa.tmp" 2> "$LMW/ngram-count.log"
  mv "$LMW/lm_orig.arpa.tmp" "$LMW/lm_orig.arpa"
fi

# 3. entropy pruning
ARPA="$LMW/lm_prune$PRUNE.arpa"
if [ "$PRUNE" = "0" ]; then ARPA="$LMW/lm_orig.arpa"
elif [ ! -f "$ARPA" ]; then
  log "pruning at $PRUNE"
  ngram -order "$ORDER" -prune "$PRUNE" -lm "$LMW/lm_orig.arpa" -write-lm "$ARPA.tmp"
  mv "$ARPA.tmp" "$ARPA"
fi

# 4. G.fst and TLG.fst (upstream tools/fst/make_tlg.sh, with our ARPA)
OUT="$OUT_ROOT/$NAME"
TGT="$WORK/graph_$NAME"
rm -rf "$TGT"; cp -r "$LANG_DIR/lang_phn" "$TGT"
log "compiling G.fst"
grep -v '<s> <s>' "$ARPA" | grep -v '</s> <s>' | grep -v '</s> </s>' | grep -v -i '<unk>' | grep -v -i '<spoken_noise>' | \
  arpa2fst --read-symbol-table="$TGT/words.txt" --keep-symbols=true - | fstprint | \
  tools/fst/eps2disambig.pl | tools/fst/s2eps.pl | \
  fstcompile --isymbols="$TGT/words.txt" --osymbols="$TGT/words.txt" --keep_isymbols=false --keep_osymbols=false | \
  fstrmepsilon | fstarcsort --sort_type=ilabel > "$TGT/G.fst"
# Kaldi/OpenFst tools can die (e.g. OOM-killed) without failing the pipeline, so check every output.
need() { [ -s "$1" ] || { log "FAILED: $1 is empty (out of memory? check dmesg; a 2 GB TLG needed >12 GB RAM to determinize)"; exit 1; }; }
need "$TGT/G.fst"
log "composing TLG.fst"
fsttablecompose "$TGT/L.fst" "$TGT/G.fst" | fstdeterminizestar --use-log=true | \
  fstminimizeencoded | fstarcsort --sort_type=ilabel > "$TGT/LG.fst"
need "$TGT/LG.fst"
fsttablecompose "$TGT/T.fst" "$TGT/LG.fst" > "$TGT/TLG.fst"
need "$TGT/TLG.fst"

mkdir -p "$OUT"
mv "$TGT/TLG.fst" "$OUT/TLG.fst"; cp "$TGT/words.txt" "$OUT/words.txt"
NGRAMS=$(grep -E '^ngram [0-9]+=' "$ARPA" | tr '\n' ' ')
cat > "$OUT/build.json" <<EOT
{"name": "$NAME", "order": $ORDER, "prune": "$PRUNE", "sil_prob": $SIL_PROB,
 "corpus_files": $(printf '%s\n' "${CORPUS[@]}" | python -c 'import json,sys; print(json.dumps([l.strip() for l in sys.stdin]))'),
 "corpus_id": "$CORPUS_ID", "arpa_counts": "$NGRAMS", "tlg_bytes": $(stat -c %s "$OUT/TLG.fst"),
 "upstream_commit": "$(git -c safe.directory='*' -C "$REPO_ROOT/nejm-brain-to-text" rev-parse HEAD)",
 "built": "$(date -Iseconds)"}
EOT
rm -rf "$TGT"
log "done: $OUT ($(du -h "$OUT/TLG.fst" | cut -f1) TLG.fst; $NGRAMS)"
