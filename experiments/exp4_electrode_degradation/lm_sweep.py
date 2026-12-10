"""Steps 4-5: sweep the language-model weight on cached RNN logits from one degradation level.

Decoder: lexicon-constrained CTC beam search (flashlight-text) over phoneme log-probs with an
n-gram KenLM. lm_weight = 0 is the lexicon-only decode (words, but no language prior), so
WER(0) - WER(best weight) is the language model's contribution, measured directly.

One row per (trial, lm_weight, word_score). Greedy PER and posterior entropy are repeated on
each row so the summary can put phoneme and word error side by side.

Run: python lm_sweep.py cache/kill_random_n64_s0.npy --out results/lm/kill_random_n64_s0.csv
"""
import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from flashlight.lib.text.decoder import (CriterionType, KenLM, LexiconDecoder,
                                         LexiconDecoderOptions, SmearingMode, Trie)
from flashlight.lib.text.dictionary import Dictionary, create_word_dict, load_words

from lm_common import BLANK, PHONEMES, SIL, normalize
from per import edit_distance, greedy_phonemes, mean_entropy

LM_WEIGHTS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
WORD_SCORES = [-1.0, 0.0, 1.0, 2.0]

# Set in the parent before forking; workers read them without copying.
EMISSIONS = None
G = {}


def log_softmax(x):
    x = x.astype(np.float32)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def build(lexicon_path, lm_path, beam, beam_threshold):
    """Runs once per worker: decoder state is not picklable."""
    tokens = Dictionary(PHONEMES)
    lexicon = load_words(lexicon_path)
    word_dict = create_word_dict(lexicon)
    lm = KenLM(lm_path, word_dict)
    sil, blank = tokens.get_index(SIL), tokens.get_index(BLANK)
    unk = word_dict.get_index("<unk>")

    trie = Trie(tokens.index_size(), sil)
    start = lm.start(False)
    for word, spellings in lexicon.items():
        widx = word_dict.get_index(word)
        _, score = lm.score(start, widx)
        for sp in spellings:
            trie.insert([tokens.get_index(t) for t in sp], widx, score)
    trie.smear(SmearingMode.MAX)

    G.update(word_dict=word_dict, lm=lm, trie=trie, sil=sil, blank=blank, unk=unk,
             beam=beam, beam_threshold=beam_threshold, decoders={})


def decoder_for(lm_weight, word_score):
    key = (lm_weight, word_score)
    if key not in G["decoders"]:
        opts = LexiconDecoderOptions(
            beam_size=G["beam"], beam_size_token=len(PHONEMES), beam_threshold=G["beam_threshold"],
            lm_weight=lm_weight, word_score=word_score, unk_score=float("-inf"), sil_score=0.0,
            log_add=False, criterion_type=CriterionType.CTC)
        G["decoders"][key] = LexiconDecoder(opts, G["trie"], G["lm"], G["sil"], G["blank"],
                                            G["unk"], [], False)
    return G["decoders"][key]


def decode_trial(i):
    em = EMISSIONS[i]
    T, N = em.shape
    out = []
    for w in LM_WEIGHTS:
        for s in WORD_SCORES:
            res = decoder_for(w, s).decode(em.ctypes.data, T, N)
            words = [G["word_dict"].get_entry(x).upper().replace("'", "")
                     for x in res[0].words if x >= 0] if res else []
            out.append((i, w, s, words))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", nargs="+")
    p.add_argument("--out", help="output CSV (one cache file)")
    p.add_argument("--out_dir", help="output folder, <tag>.csv per cache (several cache files)")
    p.add_argument("--lexicon", default="lm/lexicon.txt")
    p.add_argument("--lm", default="lm/lm.arpa")
    p.add_argument("--beam", type=int, default=50)
    p.add_argument("--beam_threshold", type=float, default=25.0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
    p.add_argument("--limit", type=int, default=None, help="first N trials only (smoke test)")
    a = p.parse_args()

    if bool(a.out) == bool(a.out_dir) or (a.out and len(a.cache) > 1):
        p.error("give --out for one cache file, or --out_dir for several")

    t_load = time.time()
    build(a.lexicon, a.lm, a.beam, a.beam_threshold)
    print(f"LM + lexicon loaded in {time.time() - t_load:.0f}s", flush=True)
    for cache in a.cache:
        out = a.out or str(Path(a.out_dir) / f"{Path(cache).stem}.csv")
        if a.out_dir and Path(out).exists():
            print(f"skip {out} (exists)")
            continue
        run_one(a, cache, out)


def run_one(a, cache, out):
    global EMISSIONS
    recs = np.load(cache, allow_pickle=True)[: a.limit]
    EMISSIONS = [np.ascontiguousarray(log_softmax(r["logits"])) for r in recs]

    # Per-trial quantities that do not depend on the LM
    base = []
    lex_words = {w.upper().replace("'", "") for w in load_words(a.lexicon).keys()}
    for i, r in enumerate(recs):
        ref = normalize(r["sentence"])
        base.append(dict(
            trial=i, session=r["session"], corpus=r["corpus"], ref=" ".join(ref),
            n_words=len(ref), oov=sum(w not in lex_words for w in ref),
            phon_err=edit_distance(greedy_phonemes(r["logits"]), list(r["true_phonemes"])),
            n_phon=len(r["true_phonemes"]), entropy=mean_entropy(r["logits"])))

    t0 = time.time()
    # The LM and trie were built in this process; forked workers share them (copy-on-write),
    # so a large n-gram is held in memory once, not once per worker.
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = []
        for k, trial_rows in enumerate(pool.imap_unordered(decode_trial, range(len(recs)), chunksize=8)):
            for i, w, s, words in trial_rows:
                ref = base[i]["ref"].split()
                rows.append({**base[i], "lm_weight": w, "word_score": s,
                             "word_err": edit_distance(words, ref), "hyp": " ".join(words)})
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(recs)} trials, {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows).sort_values(["trial", "lm_weight", "word_score"])
    df.insert(0, "tag", Path(cache).stem)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    g = df.groupby(["lm_weight", "word_score"])
    wer = (g.word_err.sum() / g.n_words.sum() * 100).unstack()
    first = df.drop_duplicates("trial")
    print(f"\n{Path(cache).stem}: PER {100 * first.phon_err.sum() / first.n_phon.sum():.2f}%  "
          f"OOV {100 * first.oov.sum() / first.n_words.sum():.2f}%  ({time.time() - t0:.0f}s)")
    print("WER % (rows lm_weight, cols word_score)\n", wer.round(2).to_string())
    print(f"wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
