"""Generates and executes notebooks/pipeline_walkthrough.ipynb (cells are defined here so edits stay reviewable).

    python notebooks/make_pipeline_walkthrough.py              # from the repo root, b2txt25 env

Needs outputs/logits/val.npz and the 1-gram / 3-gram decodes in outputs/decodes/ (see experiments/exp1).
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

OUT = Path(__file__).resolve().parent / "pipeline_walkthrough.ipynb"
LM3 = "owt2_3gram_1pct_clean_p1e-8"

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Pipeline walkthrough: from brain activity to a sentence

This notebook follows **one random validation trial** through every stage of the Experiment 1 pipeline:

```
neural features (T x 512, every 20 ms)
   │  1. RNN (frozen, pretrained)
   ▼
phoneme probabilities (T' x 41, every 80 ms)
   │  2. CTC rules ("T"): merge repeats, drop blanks
   │  3. pronunciation dictionary ("L"): phoneme runs -> words
   │  4. n-gram language model ("G"): how likely is this word sequence?
   │     (T, L and G are compiled into one graph, TLG.fst, and searched together by a beam search)
   ▼
N-best list (~100 candidate sentences, each with scores)
   │  5. OPT-6.7B rescoring: pick the candidate with the best combined score
   ▼
final sentence
```

Stages 1–4 are recomputed live where possible. The WFST beam search itself only runs in the Linux/WSL
`b2txt25_lm` env, so stage 4–5 results are read from the saved N-best files
(`outputs/decodes/val__1gram*.jsonl` and `val__owt2_3gram_1pct_clean_p1e-8*.jsonl`, produced by
`scripts/ngram_decode.py`). We compare two language models: the uniform 1-gram that ships with upstream,
and our 3-gram baseline (see `experiments/exp1_ngram_baselines`).

**Run in the `b2txt25` env (kernel "Python (b2txt25)").** It starts on trial 0, which shows every failure
mode. Set `TRIAL_INDEX = None` to draw a random trial instead (change `SEED` for a different one)."""))

cells.append(code("""TRIAL_INDEX = 0      # 0..1425; trial 0 is a good teaching example. None = random trial
SEED = 584           # used only when TRIAL_INDEX is None

import json, re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from b2t import data, metrics, paths
from b2t.logits_io import LogitsFile
from b2t.phonemes import LOGIT_TO_PHONEME, BLANK, SIL, greedy_ctc_decode, ids_to_phonemes

pd.set_option("display.max_colwidth", 80)
trials = data.load_split("val")
i = TRIAL_INDEX if TRIAL_INDEX is not None else int(np.random.default_rng(SEED).integers(len(trials)))
trial = trials[i]
print(f"Trial {i}: {trial.key}   corpus = {trial.corpus}")
print(f"Ground-truth sentence: {trial.sentence!r}")"""))

# ---------------------------------------------------------------- 1. input
cells.append(md("""## 0. The input: neural features

Each 20 ms bin has 512 numbers: for each of 256 electrodes, a *threshold-crossing count* (how many
spikes) and a *spike-band power* (how much high-frequency activity). The participant attempts to speak
the sentence while this is recorded."""))

cells.append(code("""T = trial.features.shape[0]
fig, ax = plt.subplots(figsize=(12, 3.5))
im = ax.imshow(trial.features.T, aspect="auto", cmap="magma", interpolation="nearest",
               extent=[0, T * 0.02, 512, 0], vmin=-2, vmax=3)
ax.axhline(256, color="w", lw=0.8)
ax.set_yticks([128, 384], ["threshold\\ncrossings", "spike-band\\npower"])
ax.set_xlabel("time (s)")
ax.set_title(f"Neural features: {T} bins x 512 features ({T * 0.02:.1f} s)")
fig.colorbar(im, ax=ax, label="z-scored value")
plt.show()"""))

# ---------------------------------------------------------------- 2. RNN
cells.append(md("""## 1. The RNN: one probability distribution every 80 ms

The RNN first smooths the features over time, then reads them in overlapping windows of 14 bins (280 ms),
moving 4 bins (**80 ms**) at a time. For **each window position (a "frame")** it outputs a probability
for each of 41 symbols:

* 39 phonemes (`AA`, `AE`, … `ZH`),
* `|`: a **word boundary**. The RNN was trained on phoneme sequences with `|` between words, so it
  predicts word breaks itself;
* `BLANK`: "nothing new right now". Phonemes last longer than one frame, and many frames fall between
  sounds, so most frames are blank.

This is the CTC setup (Connectionist Temporal Classification): the network doesn't need to know exactly
*when* each phoneme happens, only the order."""))

cells.append(code("""from b2t.rnn import PretrainedRNN

rnn = PretrainedRNN()
logits = rnn.logits(trial.features, trial.session)          # (frames, 41) raw scores
probs = np.exp(logits - logits.max(-1, keepdims=True)); probs /= probs.sum(-1, keepdims=True)
n_frames = len(probs)
print(f"{T} input bins (20 ms) -> {n_frames} output frames (80 ms each), {n_frames * 0.08:.1f} s")

fig, ax = plt.subplots(figsize=(12, 7))
ax.imshow(probs.T, aspect="auto", cmap="Greys", interpolation="nearest", vmin=0, vmax=1)
ax.set_yticks(range(41), LOGIT_TO_PHONEME, fontsize=7)
ax.set_xlabel("output frame (x 80 ms)")
ax.set_title("RNN output: probability of each symbol at each frame (black = 1)")
plt.show()"""))

cells.append(md("""The dark cells trace a path from top-left to bottom-right: mostly `BLANK` (top row), interrupted by
short bursts of phonemes and `|`. Below are the first 60 frames written out: the **most likely symbol per
frame** (the "argmax")."""))

cells.append(code("""best = probs.argmax(-1)
frame_table = pd.DataFrame({
    "time (s)": np.arange(n_frames) * 0.08,
    "argmax": [LOGIT_TO_PHONEME[b] for b in best],
    "p(argmax)": probs[np.arange(n_frames), best].round(2),
})
print(f"{(best == BLANK).mean():.0%} of frames are BLANK")
print(" ".join(frame_table["argmax"][:60]))"""))

# ---------------------------------------------------------------- 3. CTC
cells.append(md("""## 2. "T": collapsing frames into a phoneme string

To answer your question directly: **no, each phoneme in `Y UW | K AE N | S IY` is not one frame.**
A phoneme usually spans several frames (`Y Y`), and blanks sit between sounds. The CTC rule turns the
frame sequence into a phoneme sequence in two steps:

1. merge consecutive repeats (`Y Y UW UW` → `Y UW`)
2. delete blanks

(A blank *between* two identical symbols keeps them separate: `L BLANK L` → `L L`.)

Taking the argmax at each frame and collapsing is **greedy decoding**. It's what the 10.18% phoneme error
rate measures. In this string, word segmentation is simply wherever the RNN emitted `|`."""))

cells.append(code("""merged = [b for k, b in enumerate(best) if k == 0 or b != best[k - 1]]
greedy = [b for b in merged if b != BLANK]
assert greedy == greedy_ctc_decode(logits)

def show(ids): return " ".join(ids_to_phonemes(ids))
print(f"frames:              {len(best)} symbols")
print(f"after merge repeats: {len(merged)} symbols:  {show(merged[:30])} ...")
print(f"after drop blanks:   {len(greedy)} symbols")
print()
print("RNN (greedy):", show(greedy))
print("ground truth:", show(trial.phoneme_ids))
ed, n = metrics.seq_edits(trial.phoneme_ids.tolist(), greedy)
print(f"\\nphoneme errors: {ed} edits / {n} phonemes = {ed / n:.1%}")"""))

cells.append(md("""**How confident was the RNN?** For each symbol the greedy decoder emitted, here is the frame where it
peaked and the top-3 alternatives at that frame. Low-confidence rows are where the real decoder (which
sees these full probabilities, not just the argmax) can still choose a different phoneme if the words
make more sense."""))

cells.append(code("""rows = []
k = 0
while k < n_frames:
    if best[k] == BLANK or (k > 0 and best[k] == best[k - 1]):
        k += 1; continue
    j = k
    while j + 1 < n_frames and best[j + 1] == best[k]: j += 1     # the run of frames for this symbol
    peak = k + int(probs[k:j + 1, best[k]].argmax())
    top3 = np.argsort(probs[peak])[::-1][:3]
    rows.append({"emitted": LOGIT_TO_PHONEME[best[k]], "frames": f"{k}-{j}",
                 "top-3 at peak": ",  ".join(f"{LOGIT_TO_PHONEME[c]} {probs[peak, c]:.2f}" for c in top3),
                 "confident": probs[peak, best[k]] > 0.9})
    k = j + 1
conf = pd.DataFrame(rows)
print(f"{(~conf['confident']).sum()} of {len(conf)} emitted symbols have peak probability <= 0.9")
conf.style.apply(lambda r: ["background-color: #fde2e2" if not r["confident"] else ""] * len(r), axis=1)"""))

# ---------------------------------------------------------------- 4. L
cells.append(md("""## 3. "L": the pronunciation dictionary turns phoneme runs into words

The decoder has a dictionary (`language_model/examples/speech/s0/dict.txt`, from CMUdict, 134k entries)
listing how each word is pronounced. Stress digits (`IY1`) are stripped, since the RNN doesn't predict stress.

Splitting the greedy string at `|` and looking each chunk up shows the core problem: **many words share a
pronunciation**. The number of possible spellings of the whole sentence is the product of the counts per
word, and every one of them matches the RNN output equally well."""))

cells.append(code("""lexicon = defaultdict(set)    # pronunciation -> words
dict_path = paths.UPSTREAM_DIR / "language_model/examples/speech/s0/dict.txt"
for line in open(dict_path, encoding="utf-8", errors="ignore"):
    parts = line.split()
    if len(parts) >= 2 and re.fullmatch(r"[A-Z'\\-]+", parts[0]):
        lexicon[" ".join(re.sub(r"\\d", "", p) for p in parts[1:])].add(parts[0].lower())

def words_for(pron): return sorted(lexicon.get(pron, []), key=lambda w: (len(w), w))

chunks = [c.strip() for c in show(greedy).split("|") if c.strip()]
truth_words = metrics.normalize_text(trial.sentence).split()
table = pd.DataFrame({"phonemes (RNN)": chunks,
                      "dictionary words with exactly this pronunciation": [", ".join(words_for(c)) or "(none)" for c in chunks],
                      "# words": [len(words_for(c)) for c in chunks]})
display(table)
combos = int(np.prod([max(1, n) for n in table["# words"]]))
print(f"Ground truth words: {' '.join(truth_words)}")
print(f"Possible spellings of this exact phoneme string: {combos:,}")"""))

cells.append(md("""Note two things:

* If the RNN gets a phoneme wrong, the dictionary still happily returns real (but wrong) words. A chunk
  with **(none)** means no dictionary word has that exact pronunciation. The real decoder then has to
  pick a nearby phoneme sequence instead, using the probabilities above.
* The real decoder doesn't look up chunks one at a time like this table does. T, L and G are compiled
  into **one graph** (`TLG.fst`), and a **beam search** moves through the frames keeping the few
  thousand best partial hypotheses (phonemes + words so far + LM score) at each step. Word boundaries,
  phoneme choices and word choices are decided together."""))

# ---------------------------------------------------------------- 5. G
cells.append(md("""## 4. "G": the n-gram language model picks between spellings

The language model gives each word sequence a probability. An **n-gram** model estimates
P(word | previous N−1 words) from counts in a big text corpus:

| model | estimates | "see" vs "sci" after "you can" |
|---|---|---|
| 1-gram | P(see) | no context at all |
| 3-gram | P(see \\| you can) | "you can see" is common, "you can sci" essentially never occurs |

Here are the real decoder's top candidates for this trial with the **1-gram** LM (from the saved N-best
file). `ac` is how well the candidate matches the RNN output, `ngram` is the LM log-probability, and the
beam search ranks by `0.325·ac + ngram`."""))

cells.append(code("""def load_record(path, key):
    if not path.exists():
        print(f"(missing {path}: run scripts/ngram_decode.py in the b2txt25_lm env)"); return None
    for line in open(path):
        r = json.loads(line)
        if r["key"] == key: return r

truth = metrics.normalize_text(trial.sentence)
def nbest_table(rec, cols, n=10):
    df = pd.DataFrame(rec["nbest"])[["sentence"] + cols]
    df.insert(1, "correct?", [metrics.normalize_text(s) == truth for s in df["sentence"]])
    return df.head(n).round(1)

rec1 = load_record(paths.DECODES_DIR / "val__1gram.jsonl", trial.key)
if rec1:
    nb = pd.DataFrame(rec1["nbest"])
    gt_rank = next((r for r, s in enumerate(nb["sentence"]) if metrics.normalize_text(s) == truth), None)
    print(f"{len(nb)} candidates. Ground truth is "
          + (f"at rank {gt_rank + 1}." if gt_rank is not None else "NOT in the list."))
    print(f"Distinct n-gram scores among the top 20: {nb['ngram'][:20].round(2).nunique()}")
    display(nbest_table(rec1, ["ac", "ngram", "total"]))
    print("1-gram decoder output:", rec1["best"])"""))

cells.append(md("""Every candidate with the same number of words gets the **same** n-gram score. That's because the
1-gram that ships with upstream is **uniform**: every one of the 125k dictionary words has the same
probability (about −12.4 log-units per word). We checked this by rebuilding it with upstream's
`uniform_1gram` recipe, which lists each dictionary word exactly once: the rebuilt graph gives identical
scores. So it doesn't even know that "you" is more common than "ewe". It only restricts the output to
dictionary words. The 100 slots fill up with spellings of the same phoneme string, and the correct
sentence often doesn't make the list at all (on val: only 33% of trials).

**What a model with context would do.** First a *toy* bigram (N=2) trained on just the ~8,000
training-split sentences. It scores each sentence by how often each *pair* of adjacent words appeared in
training. Watch whether that's enough data to prefer the correct spelling."""))

cells.append(code("""import h5py

train_sents = []
for s in data.list_sessions():
    fp = paths.HDF5_DIR / s / "data_train.hdf5"
    if fp.exists():
        with h5py.File(fp, "r") as f:
            train_sents += [metrics.normalize_text(f[k].attrs["sentence_label"]) for k in f.keys()]

uni, bi = Counter(), Counter()
for s in train_sents:
    w = ["<s>"] + s.split() + ["</s>"]
    uni.update(w[:-1]); bi.update(zip(w[:-1], w[1:]))
V = len(uni) + 1

def toy_bigram_logprob(sentence):
    w = ["<s>"] + metrics.normalize_text(sentence).split() + ["</s>"]
    return sum(np.log((bi[(a, b)] + 0.1) / (uni[a] + 0.1 * V)) for a, b in zip(w[:-1], w[1:]))

print(f"toy bigram trained on {len(train_sents):,} sentences, {V:,} word types")
if rec1:
    cands = [c["sentence"] for c in rec1["nbest"][:10]]
    if truth not in [metrics.normalize_text(c) for c in cands]:
        cands.append(trial.sentence + "   <- ground truth (not in 1-gram top 10)")
    toy = pd.DataFrame({"sentence": cands, "toy bigram log P": [toy_bigram_logprob(c.split("   <-")[0]) for c in cands]})
    display(toy.sort_values("toy bigram log P", ascending=False).round(1))

w = ["<s>"] + truth.split() + ["</s>"]
pairs = list(zip(w[:-1], w[1:]))
print("Ground-truth word pairs and how often each occurs in the 8k training sentences:")
print("  " + ",  ".join(f"'{a} {b}': {bi[(a, b)]}" for a, b in pairs))"""))

cells.append(md("""Higher (less negative) is more likely. Depending on the trial, the toy model may or may not rank the
truth first. With only 8k sentences, many perfectly ordinary word pairs occur **zero times** (see the
counts above), so the model has nothing to go on. This is the core trade-off of n-grams:

* to know that "you can see" beats "you can sci" for *any* sentence, you need counts from an enormous
  corpus (the paper's 3/5-gram models were built from OpenWebText2, billions of words);
* the model must store a probability for every distinct 3- or 5-word sequence it saw, hundreds of
  millions of them, and all of them become states and arcs in the search graph. That's where the paper's
  ~60 GB (3-gram) and ~300 GB (5-gram) come from. Higher N means far more distinct sequences.

### 4b. A real 3-gram

Our baseline LM is the paper's recipe at laptop size: a 3-gram trained on a 1% sample of OpenWebText2
(95M words, with every val sentence removed so it can't have memorized the answers) and *pruned*: rare
3-grams whose removal barely changes the model are dropped. That leaves 6.6M 3-grams, a 2.1 GB search graph,
and about 5 GB of RAM to decode. Same trial, same decoder, only G changed:"""))

cells.append(code(f"""rec3 = load_record(paths.DECODES_DIR / "val__{LM3}.jsonl", trial.key)
if rec3:
    nb3 = pd.DataFrame(rec3["nbest"])
    gt_rank = next((r for r, s in enumerate(nb3["sentence"]) if metrics.normalize_text(s) == truth), None)
    print(f"{{len(nb3)}} candidates. Ground truth is "
          + (f"at rank {{gt_rank + 1}}." if gt_rank is not None else "NOT in the list."))
    print(f"Distinct n-gram scores among the top 20: {{nb3['ngram'][:20].round(2).nunique()}}")
    display(nbest_table(rec3, ["ac", "ngram", "total"]))
    print("3-gram decoder output:", rec3["best"])"""))

cells.append(md("""Now the n-gram scores differ between spellings, and junk like "yue caen cie" drops out of the
list, so the slots go to *plausible* alternatives. On trial 0 the 3-gram even fixes "as will" → "as well",
a phoneme the RNN was confident about: "as will" matches the RNN slightly better (`ac` −662.0 vs −664.4),
but "as well" is far more likely as text, and the decoder weighs both. Over all of val, the correct sentence is in the
3-gram's list for 84% of trials (vs 33%), and the best candidate in each list averages 3.6% WER (vs 19.5%).

## 5. OPT rescoring: re-ranking the N-best list

Finally, OPT-6.7B reads each candidate as a sentence and gives it a log-probability `llm`. The final score is

`total = 0.325·ac + 0.45·ngram + 0.55·llm`

and the highest total wins. OPT can only **choose** among the candidates. It can't add a sentence the
n-gram stage didn't produce."""))

cells.append(code(f"""rec2 = load_record(paths.DECODES_DIR / "val__1gram_opt-int8.jsonl", trial.key)
rec4 = load_record(paths.DECODES_DIR / "val__{LM3}_opt-int8.jsonl", trial.key)
if rec4:
    print("3-gram N-best after OPT rescoring:")
    display(nbest_table(rec4, ["ac", "ngram", "llm", "total"]))
print()
for name, r in [("1-gram          ", rec1), ("1-gram + OPT    ", rec2), ("3-gram          ", rec3), ("3-gram + OPT    ", rec4)]:
    if r:
        e, n = metrics.word_edits(trial.sentence, r["best"])
        oracle = min(metrics.word_edits(trial.sentence, c["sentence"])[0] for c in r["nbest"])
        print(f"{{name}}: {{r['best']!r:55}}  WER {{e}}/{{n}} = {{e / n:4.0%}}   (best in list: {{oracle}} errors)")
print(f"ground truth    : {{trial.sentence!r}}")"""))

cells.append(md("""## Summary: where errors come from

| stage | what can go wrong | how we measure it (val) |
|---|---|---|
| RNN | wrong / missing phonemes, missed word boundaries | greedy PER: 10.18% |
| L (dictionary) | homophones: one sound sequence, many spellings | (# spellings, above) |
| G (n-gram LM) | weak LM → the right sentence never makes the N-best list | N-best oracle WER: 19.5% (1-gram), 3.6% (3-gram) |
| OPT rescoring | picks a fluent but wrong candidate | WER vs oracle: 21.1% vs 19.5% (1-gram), **8.1% vs 3.6% (3-gram)** |

With a real n-gram, the right answer is usually *in* the list, and most remaining errors come from
picking the wrong candidate. That's the gap Experiment 2 attacks.

Try a few other `SEED`s, especially trials from the `Random` corpus (random word sequences), where the
language model can't help and sometimes actively hurts."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "b2txt25", "display_name": "Python (b2txt25)", "language": "python"},
    "language_info": {"name": "python"}})
NotebookClient(nb, timeout=900, kernel_name="b2txt25", resources={"metadata": {"path": str(OUT.parents[1])}}).execute()
nbf.write(nb, OUT)
print("wrote", OUT)
