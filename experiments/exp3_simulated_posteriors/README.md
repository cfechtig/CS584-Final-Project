# Experiment 3: simulated posteriors (Q2) — Kenneth

Build synthetic CTC posteriors from ground-truth phonemes ((a) uniform substitutions, (b) RNN
confusion-matrix substitutions, (c) + insertions/deletions) and test whether they reproduce the WER and
decoder ranking seen on real posteriors. If they do, decoders can be developed on simulated data; if only
the realistic variants do, the *kind* of error matters, not just the amount.

**Status: in progress.** Done: measured the real RNN output and its error statistics; a renderer that
turns a phoneme sequence into RNN-shaped posteriors; variants (a) and (b) calibrated to the real PER and
saved. Next: decoding on Linux.

**Inputs:** `outputs/logits/val.npz` (real posteriors + ground-truth phonemes via `LogitsFile.phoneme_ids(i)`).
**Outputs:** simulated posteriors in the same `.npz` format, so they go through `scripts/ngram_decode.py` and
`scripts/evaluate.py` (including `--override`) unchanged. Every simulation is seeded.

```bash
python scripts/simulate_posteriors.py --variant a             # -> outputs/logits/val_sim_a.npz (~20 s)
python scripts/simulate_posteriors.py --variant b             # -> outputs/logits/val_sim_b.npz
python scripts/simulate_posteriors.py --variant real-logprob  # decoder input check, see below
python scripts/ngram_decode.py --logits outputs/logits/val_sim_a.npz --lm <lm> [--opt int8]   # Linux only
python scripts/evaluate.py outputs/decodes/val_sim_a__<lm>.jsonl --override
```

Each `.npz` has a `.config.json` next to it (seed, calibration scale, target and achieved PER). Files
are regenerated from code in ~20 s each, so they are not shared; `outputs/` is git-ignored. With seed 0,
`evaluate.py` on each file gives greedy PER 10.18%, the same as `val.npz`.

**Code:** `b2t/simulate.py` — `align`, `error_stats` (RNN error statistics), `frame_stats`, `render`
(the renderer), `uniform_substitutions` / `confusion_substitutions` / `corrupt` / `calibrate` (the
variants).

## What the real RNN output looks like (val, 1,426 trials)

Measured with `frame_stats` and `error_stats`; percentiles are 10th / 50th / 90th.

- **Rhythm.** 74% of frames are blank. Each word is a blank gap (between words: 7 / 16 / 22 frames; before
  the first word: 23 / 37 / 64), then its phonemes back to back with no blanks between them (1 / 1 / 2
  frames each), then the word boundary `|` held for 3 / 4 / 5 frames.
- **Confidence.** The argmax is almost always near-certain, including on errors: the RNN is confidently
  wrong. Uncertainty shows up only at hand-offs between neighboring symbols.
- **Runner-up = neighbor in time.** The second-best class is usually the nearest different symbol in time
  (69% of peak frames, 64% of blank frames): the next phoneme "fades in" and the previous one fades out.
  Its strength falls with distance (blank frames: −7.2 at 1 frame, −18.2 at 2, −24.0 at 3; log-prob
  relative to the top class). Acoustically similar phonemes (G for K, SH for S) appear in third place.
- **Why runner-ups matter.** The decoder scales neural scores by 0.325, so a typical peak runner-up
  (−10.4 nats) costs only ~3.4 nats: an LM can swap it in if the resulting word is ~30× more likely. A
  simulator with the wrong runner-ups would show the wrong amount of LM override.
- **Stored values are raw logits** (−18 to +51), not log-probabilities. The simulator writes
  log-probabilities; the decoder most likely normalizes internally. To confirm on Linux, decode a few
  trials (`--limit 20`) from `val.npz` and from `val_sim_real_logprob.npz` (the same logits after
  log-softmax): the outputs should be identical.

## The RNN's errors

Greedy output aligned with the labels (`align` agrees with `metrics.seq_edits` on every trial):

- **PER 10.18% = substitutions 7.11 + deletions 1.97 + insertions 1.10** (41,392 label phonemes). About
  70% of errors are swaps, so variants (a)/(b) model most of them and (c) the remaining 30%.
- **Swaps are structured:** voicing pairs (D→T 7.2% of D, Z→S 7.0%, G→K 8.9%, P→B 5.7%, T→D, S→Z) and
  neighboring vowels (IH→EH/AH, IY→IH, AE→EH, ER→AH). Uniform swaps (variant a) would instead produce
  pairs the RNN almost never confuses.
- **Deleted/inserted phonemes** are short, frequent ones (deleted: T, N, HH, K, R; inserted: T, AH, N).
  Word boundaries are rarely deleted or inserted.
- **Prediction:** realistic swaps often turn one real word into another (bed/bet), which an LM cannot
  easily undo, while uniform swaps mostly create non-words. At the same PER, variant (a) should give lower
  WER than the real posteriors and variant (b) should come closer.
- The confusion matrix is sparse (~2,900 swaps over ~1,600 possible pairs), so variant (b) will smooth it.
- These statistics come from the val split, which is also the evaluation set. The simulator uses only
  aggregate counts, never a trial's own RNN output, so no trial's errors are copied.

## The renderer

`render(tokens, n_frames, stats, rng, partner)` turns a phoneme sequence into (T, 41) log-probabilities:

- **Timing:** blank gap, the word's phonemes back to back, then `|`; run lengths are sampled from the real
  distributions and gaps are stretched so T equals the real trial's length. Identical neighboring
  phonemes get one blank between them, or CTC would merge them.
- **Scores:** the intended symbol is the confident winner whether or not it is correct. The runner-up is
  the nearest neighbor in time with a strength drawn for that distance; the third-best class on peak
  frames is `partner(token)` (the only part that differs between variants: uniform for (a), confusion-based
  for (b)); the remaining classes get the real background level plus noise.

**Checks** (`exp3_explore.ipynb`, a scratch notebook that is not committed):

- Rendering the *true* phonemes decodes back to the truth on **1,426 / 1,426** trials (0.000% PER), with
  every trial at its real length. So the renderer adds no errors of its own.
- Blank fraction 74.0% (real 74.2%). Runner-up strength by distance on blank frames matches the real
  profile to within 0.3 nats at every distance; background levels match exactly.

**Known gaps** (same for all variants, so they should not change the comparison; report as limitations):

- Peak-frame runner-ups are 1–3 nats stronger than real at distances 1–3.
- The runner-up is the time neighbor more often than in real output (79% vs 69% of peak frames, 96% vs
  64% of blank frames). What the real RNN proposes the rest of the time is not modeled.

## Adding errors: variants (a) and (b)

Each label phoneme `a` is swapped with probability `p_sub[a]` for a phoneme drawn from row `M[a]`
(`corrupt`); the swapped sequence is then rendered. Both variants are calibrated (`calibrate`, bisection on a
single scale factor, seed 0) so that their PER equals the real RNN's 10.178%:

| variant | who gets swapped | swapped into | scale | PER (corrupted / rendered greedy) |
|---|---|---|---|---|
| (a) uniform | every phoneme, probability 0.1325 | any other phoneme, equally likely | 0.1325 | 10.178% / 10.178% |
| (b) confusion | each phoneme at the RNN's own swap rate for it, × 1.4506 | what the RNN swaps it into (counts + 0.1 smoothing per pair) | 1.4506 | 10.178% / 10.178% |

- **Word boundaries are never swapped** in either variant, since the RNN almost never confuses them.
- **The renderer adds no errors**, so the rendered output's greedy PER equals the corrupted sequences' PER
  exactly, and greedy decoding returns the corrupted sequence on every trial.
- **(b) copies which phonemes go wrong, not only what they become:** real swap rates range from 1.0% (DH) to
  22.2% (CH) of each phoneme's occurrences. Its most common swaps are the RNN's (D→T, IH→AH, T→D, Z→S,
  S→Z, IH→EH, IY→IH, N→T), while (a)'s are arbitrary (IH→L, AH→G, T→AH).
- **Both variants turn all of the error budget into substitutions.** The real 10.18% is 7.11 substitutions
  + 3.07 insertions/deletions; (a) and (b) reach 10.18% with substitutions alone (hence (b)'s scale of
  1.45), and (c) will split the budget like the RNN does.
- The third-best class on peak frames comes from the same row `M[s]` (`matrix_partner`), so in (b) the
  near-misses the decoder sees are also the RNN's typical confusions.

### Deviation from the proposal

The proposal adds "blank/timing structure" only in variant (c). We render **all** variants with the
realistic timing and scores, so (a), (b) and (c) differ only in the kind of error. Otherwise (c) would
change two things at once and a mismatch in (a)/(b) could come from unrealistic timing rather than the
errors themselves.

## Next steps

1. ~~Corruption: (a) uniform and (b) confusion-matrix substitutions, calibrated to 10.18%.~~ Done.
2. ~~Save each variant in the `val.npz` format~~ (`scripts/simulate_posteriors.py`). Done.
3. On Linux (Colab or a teammate): confirm the raw-logits vs log-probabilities equivalence, then decode
   each variant with the 3-gram clean LM, with and without OPT (1-gram decoders if time allows).
4. `evaluate.py --override` on each, and compare WER, decoder ranking and override metrics with the real
   posteriors.
5. Variant (c): add insertions and deletions at the measured rates.
