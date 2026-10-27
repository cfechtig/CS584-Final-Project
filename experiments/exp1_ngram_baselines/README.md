# Experiment 1: n-gram baselines (Q1) — Charlie

WFST beam search with an n-gram LM, optionally followed by OPT-6.7B rescoring, on the pretrained
RNN's val-split posteriors. Produces the N-best lists that Experiment 2 rescores/corrects.

**Baseline for the other experiments: `owt2_3gram_1pct_clean_p1e-8` (+ OPT-6.7B int8), 8.09% WER.**

## Why a proxy LM

The paper's 3-gram/5-gram LMs need ~60 GB / ~300 GB RAM to decode. The 1-gram that ships with
upstream is *uniform*: every word in the 125k vocabulary gets the same probability (it is upstream's
`uniform_1gram` recipe; our rebuild matches its TLG.fst byte-for-byte in size and its scores exactly), so it
cannot tell "you" from "ewe". So we rebuilt the paper's LM recipe at a size that fits on a laptop:

- **same text source**: OpenWebText2 (17.1M documents), normalized with upstream's `format_lm_data.py`;
- **same vocabulary and lexicon** (upstream `dict.txt`, CMUdict 125k words), **same SRILM settings**,
  **same graph recipe** (silence probability 0.9, verified against the shipped 1-gram);
- **different size**: a 1% random sample of documents (95M words) instead of all of it, and entropy
  pruning at 1e-8 instead of upstream's 1e-9.

### Val sentences inside the LM corpus

389 of the 1,426 val sentences (27%) occur verbatim in OpenWebText2: all 80 "Openwebtext" prompts,
44/45 Harvard, 239/1037 Switchboard (mostly short lines like "of course"), 26/225 frequent-word, 0/39
random. The paper's full-corpus LM had seen all of them. We therefore report two LMs that differ only in
this overlap:

- **clean** (default): every occurrence of a val sentence is removed from the LM training text.
- **as-is**: the same text plus those occurrences, sampled at the corpus rate, with at least one copy
  of each overlapping sentence (`scripts/lm_asis_hits.py`). This approximates the paper's exposure.

`evaluate.py --overlap` splits WER by whether the trial's sentence is in OpenWebText2
(`results/owt2_val_overlap.json`). On the 1,037 non-overlapping trials both LMs score the same, as they
should. Test-split sentences are not public, so they can't be checked.

## Results (val, 1,426 trials)

| system | WER | CER | N-best oracle WER | GT in N-best | WER in-corpus / not (n=389 / 1037) |
|---|---|---|---|---|---|
| RNN greedy, no LM | PER 10.18% | – | – | – | – |
| uniform 1-gram (upstream) | 40.06% | 19.66% | 19.51% | 33% | 41.34 / 39.62 |
| uniform 1-gram + OPT int8 | 21.14% | 11.82% | 19.51% | 33% | 21.93 / 20.87 |
| **3-gram clean** | 10.77% | 6.96% | 3.62% | 84% | 12.09 / 10.31 |
| **3-gram clean + OPT int8** | **8.09%** | 5.38% | 3.62% | 84% | 9.26 / 7.68 |
| 3-gram as-is | 10.06% | 6.51% | 3.20% | 86% | 9.34 / 10.31 |
| 3-gram as-is + OPT int8 | 7.69% | 5.12% | 3.20% | 86% | 7.65 / 7.70 |
| paper's released predictions (LM unknown, likely 5-gram + OPT fp16) | 6.32% | 4.24% | – | – | – |

3-gram = `owt2_3gram_1pct_{clean,asis}_p1e-8`: 125k 1-grams, 5.56M 2-grams, 6.64M 3-grams, 2.1 GB TLG.fst.
Metrics JSONs: `results/exp1_*.json`.

## Using the baseline (Exp 2–4)

Resources measured on val: the 3-gram decodes 1,426 trials in ~3 min with **~5 GB RAM** (CPU only).
With OPT int8 it takes ~11 min and needs **~8 GB GPU memory and ~12 GB RAM** while OPT loads.

Nothing here needs rebuilding: `python scripts/hf_baseline.py fetch` downloads the val logits and all
N-best files, and `fetch --lm` adds the baseline LM (from
[`chafec/cs584-b2t-baseline`](https://huggingface.co/datasets/chafec/cs584-b2t-baseline)).

- **Exp 2 (rescoring / LLM decoding)** needs no LM, just the N-best files
  `outputs/decodes/val__owt2_3gram_1pct_clean_p1e-8.jsonl` (and `_opt-int8`), which carry the
  acoustic, n-gram and OPT scores of every candidate.
- **Exp 3/4 (new posteriors)**: write logits with `b2t.logits_io.save_logits`, then decode them exactly
  as the baseline was decoded:

```bash
# b2txt25_lm (Linux/WSL/Colab)
python scripts/hf_baseline.py fetch --lm     # once
python scripts/ngram_decode.py --logits outputs/logits/<yours>.npz --lm owt2_3gram_1pct_clean_p1e-8 [--opt int8]
python scripts/evaluate.py outputs/decodes/<yours>__owt2_3gram_1pct_clean_p1e-8[_opt-int8].jsonl --overlap
```

## Reproduce from scratch

Only needed to rebuild the LMs (the build peaks at ~15 GB RAM; on WSL set `memory=18GB` and
`autoMemoryReclaim=dropcache` in `%UserProfile%\.wslconfig`). About 2 hours end to end.

```bash
# b2txt25
python scripts/rnn_inference.py --split val                         # -> outputs/logits/val.npz
python scripts/evaluate.py outputs/logits/val.npz                   # greedy PER
python scripts/evaluate.py nejm-brain-to-text/model_training/rnn_baseline_submission_file_valsplit.csv \
    --refs outputs/logits/val.npz --save exp1_upstream_reference_csv

# b2txt25_lm (Linux/WSL)
bash envs/build_lm_tools.sh                                         # SRILM + Kaldi graph tools, once
W=~/.cache/b2t/lm_build
curl -L -o $W/openwebtext2.jsonl.zst.tar \
    https://huggingface.co/datasets/segyges/OpenWebText2/resolve/main/openwebtext2.jsonl.zst.tar   # 29 GB
python scripts/lm_corpus.py --tar $W/openwebtext2.jsonl.zst.tar --out $W/owt2 --refs outputs/logits/val.npz  # ~50 min
cp $W/owt2/overlap.json results/owt2_val_overlap.json
python scripts/lm_asis_hits.py --hits $W/owt2/val_hits.txt --fraction 0.01 --out $W/owt2/asis_hits_1pct.txt
bash scripts/build_ngram.sh owt2_3gram_1pct_clean_p1e-8 3 1e-8 $W/owt2/buckets/00.txt          # ~15 min
bash scripts/build_ngram.sh owt2_3gram_1pct_asis_p1e-8  3 1e-8 $W/owt2/buckets/00.txt $W/owt2/asis_hits_1pct.txt

for lm in owt2_3gram_1pct_clean_p1e-8 owt2_3gram_1pct_asis_p1e-8 1gram; do
  python scripts/ngram_decode.py --logits outputs/logits/val.npz --lm $lm
  python scripts/ngram_decode.py --logits outputs/logits/val.npz --lm $lm --opt int8
done
python scripts/evaluate.py outputs/decodes/val__owt2_3gram_1pct_clean_p1e-8_opt-int8.jsonl --overlap \
    --save exp1_owt2_3gram_1pct_clean_opt-int8                      # likewise for the other decodes
```

Decoder settings are upstream's published command (`acoustic_scale=0.325, blank_penalty=90,
alpha=0.55, nbest=100`). OPT-6.7B runs in 8-bit (`--opt int8`); upstream used fp16, so LLM scores differ
slightly (`--opt fp16 --gpu-mem 10GiB` offloads to CPU if you want to check).

### Remaining gap to 6.32%

Our corpus is 1% of the paper's and is pruned 10× harder, and the paper likely used a 5-gram. With the
as-is LM the gap is 7.69% vs 6.32%. A larger slice (more buckets) or a 5-gram should close part of it, at
the cost of a bigger TLG.fst. The N-best lists already contain much better sentences (oracle 3.2-3.6%),
so most of the remaining error is in *choosing* from them, which is exactly what Experiment 2 targets.
