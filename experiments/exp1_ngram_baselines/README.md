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

## LM-override metrics

`b2t/override.py` measures how much the LM overrides the neural evidence (the proposal's Evaluation
section). Each trial has three phoneme sequences: the truth labels R, the RNN's greedy no-LM output G, and
the decoded sentence H, converted to phonemes with `g2p_en` (the same recipe as the dataset's labels).

- **drift**: edits(G, H) / len(G), aggregated like WER. How much the decoder rewrote the RNN's output.
- **helped / hurt / neutral**: per trial, whether H is closer to R than G was (helped), farther (hurt), or equal.
  Word-perfect decodes use R as H, so alternate pronunciations don't count against them.
- **fluency gain**: on trials with word errors, GPT-2 small's mean log-prob per token of the decoded sentence
  minus that of the truth (nats/token; > 0 = the error made the sentence more fluent), with a seeded bootstrap
  95% CI. The `random` row (random word sequences, where the LM can't legitimately help) is the override measure;
  the `all` row covers every error trial and measures how natural a decoder's mistakes sound.
- **by RNN confidence**: everything above split into quartiles of mean per-frame posterior entropy
  (Q1 = most confident).

```bash
python scripts/evaluate.py outputs/decodes/<decode>.jsonl --overlap --override [path/to/logits.npz] --save <name>
```

`--override` defaults to `outputs/logits/val.npz`; Exp 3/4 pass the logits their decodes came from. The fluency
check needs `transformers` (downloads GPT-2, ~500 MB); `--no-fluency` skips it.

| decoder | WER | drift | helped | hurt | hurt Q1 / Q2 / Q3 / Q4 |
|---|---|---|---|---|---|
| uniform 1-gram | 40.06% | 8.58% | 21.0% | 43.1% | 44.3 / 41.0 / 43.3 / 44.0 |
| uniform 1-gram + OPT int8 | 21.14% | 8.37% | 34.2% | 30.0% | 33.1 / 27.0 / 29.8 / 30.3 |
| 3-gram clean | 10.77% | 8.53% | 50.1% | 11.9% | 10.1 / 10.7 / 13.5 / 13.4 |
| **3-gram clean + OPT int8** | **8.09%** | **8.60%** | **55.1%** | **7.3%** | **5.0 / 6.2 / 8.1 / 9.8** |

Fluency gain (nats/token, 95% CI; "more fluent" = share of error trials where the decode beats the truth):

| decoder | Random error trials | n | more fluent | all error trials | n | more fluent |
|---|---|---|---|---|---|---|
| uniform 1-gram | +0.52 (+0.02, +0.97) | 39 | 66.7% | −2.44 (−2.52, −2.37) | 1343 | 3.9% |
| uniform 1-gram + OPT int8 | +0.03 (−0.44, +0.55) | 35 | 57.1% | −1.77 (−1.85, −1.68) | 984 | 5.7% |
| 3-gram clean | +0.91 (+0.32, +1.54) | 35 | 65.7% | −0.65 (−0.73, −0.57) | 556 | 20.5% |
| **3-gram clean + OPT int8** | **+0.99 (+0.52, +1.48)** | **37** | **78.4%** | **−0.38 (−0.48, −0.28)** | **423** | **29.6%** |

Metrics JSONs: `results/exp1_*_override.json`.

- **Stronger LMs rewrite the same amount, but in a better direction.** Drift is ~8.5% for every decoder;
  helped rises from 21% to 55% and hurt falls from 43% to 7%.
- **Weaker signal, more rewriting.** For every decoder, drift rises about 3–4× from Q1 to Q4. With the 3-gram
  decoders, hurt also rises (5.0% → 9.8% for the baseline); with the 1-gram it stays flat.
- **The uniform 1-gram overrides by deleting words.** Its decodes are ~5.6% shorter than the references (3-gram:
  within 0.1%), often dropping a short word the RNN clearly heard ("I hope to see you there" → "hope to sci
  yew there"): every word costs the same under a uniform LM, so fewer words score better.
- **On random-word trials, the 3-gram decoders make errors more fluent; the evidence is suggestive.** Their
  mean gain is about +0.9 to +1.0 nats/token, against about 0 for 1-gram + OPT, but the CIs still overlap
  slightly (3-gram + OPT: +0.52 to +1.48; 1-gram + OPT: −0.44 to +0.55). The
  uniform 1-gram (+0.5) overlaps both, and with only ~37 trials per decoder this needs more random-word trials
  (e.g. from the train split) to settle. A yes/no "more fluent" rate alone could not separate the decoders.
- **Stronger LMs make mistakes that sound natural.** Across all error trials, errors are less fluent than the
  truth for every decoder, but the gap shrinks steadily with LM strength (−2.44 → −0.38 nats/token), and the
  share of errors that read *more* fluently than what was said grows from 4% to 30%. Better decoders make fewer
  errors, but the ones left are plausible sentences, which are harder for a user or listener to catch.
  (Each decoder's error trials differ, so this compares error quality, not the same trials.)

**Conversion check (val):** converting the ground-truth sentences reproduces the dataset's phoneme labels
exactly for 1,334 / 1,426 trials (93.5%). The differences are alternate dictionary pronunciations (e.g.
"waited" `IH` vs `AH`), and only 1 trial differs in word boundaries. This adds a phoneme error floor of
**0.34%** (`conversion_floor_per` in the report), small next to the RNN's 10.18% greedy PER. On the decoded
side, at most 0.1% of words fall outside `g2p_en`'s dictionary (where it guesses a pronunciation), and excluding
those trials changes no hurt rate by more than 0.1 points.
