"""Transformer rescoring: n-gram beam search -> top-K sentences -> GPT-2 rescoring.

Pass 1 (lm_sweep's decoder, fixed n-gram weight): keep the K best distinct word sequences per
trial with their pass-1 score (acoustic + weighted n-gram + word bonus).
Pass 2: GPT-2 log-probability of each candidate sentence.
The final choice maximizes  pass1 + alpha * gpt2 + beta * n_words ; alpha, beta are tuned
2-fold by rescore_summary.py. alpha = beta = 0 is the n-gram-only answer.

One row per (trial, candidate). The 3-gram is the pass-1 LM because its vocabulary keeps
apostrophes ("don't"), which GPT-2 needs; the 5-gram strips them.

Run: python lm_rescore.py cache/kill_random_n{0,64,128,192}_s0.npy --out_dir results/gpt2
"""
import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

import lm_sweep as S
from lm_common import normalize
from per import edit_distance, greedy_phonemes, mean_entropy

CFG = {}


def nbest(i):
    em = S.EMISSIONS[i]
    T, N = em.shape
    res = S.decoder_for(CFG["w"], CFG["s"]).decode(em.ctypes.data, T, N)
    seen = {}
    for r in res:                          # sorted best-first; keep first (best) score per sentence
        words = tuple(S.G["word_dict"].get_entry(x) for x in r.words if x >= 0)
        if words not in seen:
            seen[words] = r.score
        if len(seen) == CFG["k"]:
            break
    return i, list(seen.items())


def as_text(words):
    """Upper-case lexicon words -> ordinary sentence casing for GPT-2 ("I'm going home.")."""
    if not words:
        return ""
    ws = [w.lower() for w in words]
    ws = ["I" + w[1:] if w == "i" or w.startswith("i'") else w for w in ws]
    t = " ".join(ws)
    return t[0].upper() + t[1:] + "."


def gpt2_scorer(name, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def score(texts, batch=64):
        out = []
        for b in range(0, len(texts), batch):
            chunk = texts[b:b + batch]
            ids = [[tok.bos_token_id] + tok.encode(t) for t in chunk]
            L = max(map(len, ids))
            x = torch.full((len(ids), L), tok.eos_token_id)
            mask = torch.zeros((len(ids), L))
            for j, s in enumerate(ids):
                x[j, :len(s)] = torch.tensor(s)
                mask[j, :len(s)] = 1
            x, mask = x.to(device), mask.to(device)
            logp = torch.log_softmax(model(x, attention_mask=mask).logits[:, :-1].float(), -1)
            tgt = logp.gather(-1, x[:, 1:, None])[..., 0] * mask[:, 1:]
            out += tgt.sum(1).tolist()       # natural-log probability of the whole sentence
        return out
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", nargs="+")
    p.add_argument("--out_dir", default="results/gpt2")
    p.add_argument("--lexicon", default="lm/lexicon.txt")
    p.add_argument("--lm", default="lm/lm.arpa")
    p.add_argument("--lm_weight", type=float, default=4.0)
    p.add_argument("--word_score", type=float, default=0.0)
    p.add_argument("--k", type=int, default=10, help="candidates kept per trial")
    p.add_argument("--beam", type=int, default=100)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    CFG.update(w=a.lm_weight, s=a.word_score, k=a.k)

    # Pass 1 for every file first: forked decoder workers must not coexist with an active GPU.
    t0 = time.time()
    S.build(a.lexicon, a.lm, a.beam, 25.0)
    tables = {}
    for cache in a.cache:
        recs = np.load(cache, allow_pickle=True)[: a.limit]
        S.EMISSIONS = [np.ascontiguousarray(S.log_softmax(r["logits"])) for r in recs]
        with mp.get_context("fork").Pool(a.workers) as pool:
            cands = dict(pool.imap_unordered(nbest, range(len(recs)), chunksize=8))
        rows = []
        for i, r in enumerate(recs):
            ref = normalize(r["sentence"])
            common = dict(trial=i, session=r["session"], corpus=r["corpus"], ref=" ".join(ref),
                          n_words=len(ref),
                          phon_err=edit_distance(greedy_phonemes(r["logits"]), list(r["true_phonemes"])),
                          n_phon=len(r["true_phonemes"]), entropy=mean_entropy(r["logits"]))
            for rank, (words, s1) in enumerate(cands[i]):
                hyp = normalize(" ".join(words))
                rows.append({**common, "rank": rank, "pass1": s1, "n_hyp": len(hyp),
                             "word_err": edit_distance(hyp, ref), "hyp": " ".join(hyp),
                             "text": as_text(words)})
        tables[cache] = pd.DataFrame(rows)
        print(f"pass 1 {Path(cache).stem}: {len(rows)} candidates, {time.time() - t0:.0f}s", flush=True)

    import torch
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    score = gpt2_scorer(a.model, device)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for cache, df in tables.items():
        t1 = time.time()
        df["gpt2"] = score(df.text.tolist())
        df.insert(0, "tag", Path(cache).stem)
        out = Path(a.out_dir) / f"{Path(cache).stem}.csv"
        df.to_csv(out, index=False)
        top = df[df["rank"] == 0]
        oracle = df.groupby("trial").word_err.min().sum()
        print(f"{Path(cache).stem}: n-gram WER {100 * top.word_err.sum() / top.n_words.sum():.2f}%  "
              f"oracle@{a.k} {100 * oracle / top.n_words.sum():.2f}%  "
              f"({a.model} on {device}, {time.time() - t1:.0f}s) -> {out}", flush=True)


if __name__ == "__main__":
    main()
