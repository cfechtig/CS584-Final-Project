# Experiment 3: simulated posteriors (Q2) — Kenneth

Build synthetic CTC posteriors from ground-truth phonemes ((a) uniform substitutions, (b) RNN
confusion-matrix substitutions, (c) + insertions/deletions) and test whether they reproduce the WER and
decoder ranking seen on real posteriors. If they do, decoders can be developed on simulated data; if only
the realistic variants do, the *kind* of error matters, not just the amount.

**Status: experiments done; the report section is next.** Done: measured the real RNN output and its error statistics; a renderer that
turns a phoneme sequence into RNN-shaped posteriors; variants (a) and (b) calibrated to the real PER,
decoded (3-gram clean, with and without OPT int8) and scored; two fixes (round 2) and variant (c) (round 3)
decoded and scored without OPT; OPT on variant (c) with both LMs (round 4).
**Results:** at the same PER, (a) and (b) give about twice the real WER ([Results](#results-variants-a-and-b)).
Keeping the true phoneme close behind a wrong winner closes the whole gap and overshoots; clustering errors by
trial fixes the per-corpus pattern but not the overall WER. With both fixes, (b) comes within 3 points of real
and is closer than (a) ([Round 2](#round-2-results-with-the-fixes)). Variant (c), which also has deletions and
insertions, is the closest with the 3-gram: 9.04% WER vs 10.77% real ([Round 3](#round-3-results-for-variant-c)).
With OPT it keeps the real ranking of all four decoders, and 3-gram + OPT gives 7.40% vs 8.09% real
([Round 4](#round-4-opt-on-variant-c), [Answer to Q2](#answer-to-q2)).

**Inputs:** `outputs/logits/val.npz` (real posteriors + ground-truth phonemes via `LogitsFile.phoneme_ids(i)`).
**Outputs:** simulated posteriors in the same `.npz` format, so they go through `scripts/ngram_decode.py` and
`scripts/evaluate.py` (including `--override`) unchanged. Every simulation is seeded. Pass the simulated file to
`--override`: on its own the flag measures override against the real `val.npz`.

```bash
python scripts/simulate_posteriors.py --variant a             # -> outputs/logits/val_sim_a.npz (~20 s)
python scripts/simulate_posteriors.py --variant b             # -> outputs/logits/val_sim_b.npz
python scripts/simulate_posteriors.py --variant real-logprob  # decoder input check, see below
python scripts/simulate_posteriors.py --variant b --recoverable --cluster   # fixes -> val_sim_b_rc.npz (_r, _c alone)
python scripts/simulate_posteriors.py --variant c --recoverable --cluster   # variant (c) -> val_sim_c_rc.npz
python scripts/ngram_decode.py --logits outputs/logits/val_sim_a.npz --lm <lm> [--opt int8]   # Linux only
python scripts/evaluate.py outputs/decodes/val_sim_a__<lm>.jsonl --override outputs/logits/val_sim_a.npz
```

**Decoding on Colab:** [`colab_decode.ipynb`](colab_decode.ipynb) does the Linux-only part end to end: sets up
`b2txt25_lm` (Miniforge + `envs/setup_lm_env.sh`, ~20–30 min per Colab session), fetches `val.npz` and the
baseline LM, regenerates the files above, runs the decoder check, decodes (a) and (b) with the clean 3-gram
with and without OPT int8, scores them with `--override` against their own simulated posteriors, and
downloads `results/exp3_*.json`. The repo is private, so the clone cell reads a GitHub token from a Colab
secret named `GH_TOKEN` (read-only Contents access is enough). Decodes of test subsets must use `--out` to a new file: `ngram_decode.py`
resumes into an existing file, and `fetch` has already put the full baseline decodes at the default paths.

Each `.npz` has a `.config.json` next to it (seed, calibration scale, target and achieved PER). Files
are regenerated from code in ~20 s each, so they are not shared; `outputs/` is git-ignored. With seed 0,
`evaluate.py` on each file gives greedy PER 10.18%, the same as `val.npz`.

**Code:** `b2t/simulate.py` — `align`, `error_stats` (RNN error statistics), `frame_stats`, `render`
(the renderer), `uniform_substitutions` / `confusion_substitutions` / `indel_rates` / `corrupt` / `calibrate`
(the variants), `trial_weights` / `fit_clustering` (clustering).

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
  log-softmax): the outputs should be identical. **Confirmed on Colab (2026-12-02):** on 20 trials the
  best sentences and the full N-best lists, scores included, are identical, so the decoder normalizes its
  input and simulated log-probabilities are a valid substitute.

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

## Results: variants (a) and (b)

Decoded on Colab with `colab_decode.ipynb` (seed 0; the Colab files had the same calibration scales as
the local ones). Real = Exp 1 baseline on `val.npz`. Override metrics are measured against each file's
own greedy output. Results: `results/exp3/exp3_sim_*.json` (with each file's `val_sim_*.config.json`).

| posteriors | PER | WER 3-gram | WER + OPT | drift | helped | hurt | truth in N-best | oracle WER |
|---|---|---|---|---|---|---|---|---|
| real | 10.18% | **10.77%** | **8.09%** | 8.5% | 50.1% | 11.9% | 84.2% | 3.6% |
| (a) uniform | 10.18% | 20.04% | 16.47% | 12.2% | 46.4% | 33.0% | 65.8% | 7.5% |
| (b) confusion | 10.18% | 22.12% | 18.41% | 12.0% | 40.3% | 39.0% | 62.8% | 8.5% |

(drift / helped / hurt are for the 3-gram decode; N-best columns are the same with and without OPT.)

- **Same PER, about twice the WER.** Neither variant reproduces the real WER.
- **The decoder ranking is preserved:** OPT rescoring helps on all three (real −2.7 points, (a) −3.6,
  (b) −3.7), though the relative gain is smaller on simulated data (18% vs 25%).
- **(b) is worse than (a), not closer to real.** The prediction that realistic swaps make more real-word
  errors held ((b) WER > (a)), but that moves it *away* from the real posteriors, because of the two
  differences below.
- **The LM hurts far more often on simulated data** (hurt 33–39% vs 12%), and the truth makes the N-best
  list far less often (63–66% vs 84%).

**Why** (measured locally on the same files, scratch analysis):

1. **The real RNN's errors are recoverable; the simulated ones are not.** On a real substitution, the true
   phoneme is the runner-up at that frame 39% of the time and in the top 5 71% of the time. In (a) and
   (b) it is the runner-up 0.6% / 2.4% of the time and in the top 5 6% / 17%. The renderer always gives
   second place to the time neighbor, so after a swap the truth is buried and the LM cannot bring it back.
2. **Real errors cluster in hard trials; simulated ones are spread evenly.** 31% of real trials have no
   phoneme errors versus 6% for (a)/(b); per-trial PER varies twice as much (sd 0.103 vs 0.057). By
   corpus, real PER ranges from 3.9% (Freq words) to 16.5% (Harvard), while the simulation gives every
   corpus about 10%; e.g. Freq-words WER is 3.4% real vs 20–23% simulated. (We expected spreading errors
   over more sentences to raise overall WER; round 2 showed it does not, see below.)

So matching PER, even with the RNN's own confusions, is not enough. Round 2 tests which of the two
differences matters.

## Fixes: recoverable and clustered errors

Both are optional flags of `simulate_posteriors.py`, so the original (a)/(b) files are unchanged (checked: the
regenerated `val_sim_b.npz` is bit-identical). Both use only aggregate statistics of the real output.

- **Recoverable swaps (`--recoverable`, suffix `r`).** `error_stats` now records, for each real substitution,
  the true phoneme's log-probability relative to the wrong winner at that token's first frame
  (`truth_score`, 2,944 samples). When a token is swapped, `render` gives the true class one score drawn
  from these samples on every frame of the token.
- **Clustered errors (`--cluster`, suffix `c`).** Each trial gets a difficulty weight that multiplies its
  swap probabilities: its corpus's real PER relative to the overall PER (Freq words easy, Harvard hard) times
  Gamma noise with mean 1 (`trial_weights`). `fit_clustering` picks the Gamma shape whose share of
  error-free trials, after recalibrating to 10.178%, is closest to real; it picked shape 1.0 for both
  variants (scale 0.1439 for (a), 1.5521 for (b)).

Checked locally on the generated files (PER stays 10.178% for all; real values in brackets):

| file | error-free trials | per-trial PER sd | PER Freq words / Harvard | truth 2nd after a swap | truth in top 5 |
|---|---|---|---|---|---|
| real | 30.9% | 0.103 | 3.9% / 16.5% | 39.4% | 70.9% |
| (a), (b) | 6.2–6.6% | 0.057–0.058 | ~10% / ~10% | 0.6–2.4% | 6–17% |
| `a_r`, `b_r` | unchanged | unchanged | unchanged | 50.5–53.0% | 97% |
| `a_c`, `b_c` | 29.2–29.6% | 0.119–0.120 | 3.9–4.3% / 16.0–16.8% | unchanged | unchanged |
| `b_rc` | 29.6% | 0.119 | 3.9% / 16.0% | 51.2% | 97% |

- Clustering matches real closely; per-trial spread is slightly larger than real.
- **Recoverable swaps overshoot on rank:** the truth's *score* comes from the real values, but in the
  renderer fewer other classes compete near the top than in real output (the known renderer gap), so the
  truth ends up second, and in the top 5, more often than real. Expect these files to be somewhat *easier*
  than real for the LM; report as a limitation.

## Round 2: results with the fixes

Decoded on Colab 2026-12-03 (`colab_decode.ipynb`; the Colab configs are identical to the local ones). A GPU
quota limit stopped the OPT decodes, so round 2 is 3-gram clean for all six fixed files plus the uniform
1-gram for `b_rc`. Same metrics as above, 3-gram clean:

| posteriors | WER | hurt | helped | drift | truth in N-best | oracle WER | WER Freq words / Harvard / Random |
|---|---|---|---|---|---|---|---|
| **real** | **10.77%** | 11.9% | 50.1% | 8.5% | 84.2% | 3.6% | 3.4 / 30.3 / 40.0 |
| (a) | 20.04% | 33.0% | 46.4% | 12.2% | 65.8% | 7.5% | 19.9 / 31.1 / 55.0 |
| `a_r` | 5.56% | 5.5% | 84.0% | 11.0% | 97.5% | 0.4% | 3.5 / 16.7 / 20.5 |
| `a_c` | 20.58% | 30.2% | 34.6% | 11.5% | 70.4% | 10.8% | 7.4 / 45.3 / 54.5 |
| `a_rc` | 6.19% | 7.6% | 63.3% | 10.8% | 95.2% | 0.9% | 2.4 / 20.0 / 34.5 |
| (b) | 22.12% | 39.0% | 40.3% | 12.0% | 62.8% | 8.5% | 23.0 / 33.9 / 56.0 |
| `b_r` | 6.67% | 7.3% | 81.2% | 10.8% | 95.1% | 0.9% | 6.0 / 15.6 / 34.0 |
| `b_c` | 22.73% | 34.9% | 28.4% | 10.8% | 66.8% | 12.3% | 8.5 / 43.6 / 56.0 |
| **`b_rc`** | **7.94%** | 8.2% | 62.1% | 10.5% | 92.2% | 1.8% | 3.4 / 24.2 / 31.0 |

- **Recoverability is what sets the WER level.** Keeping the truth close behind a wrong winner takes (a) from
  20.0% to 5.6% and (b) from 22.1% to 6.7%: it closes the whole gap and overshoots, as expected from the
  rank overshoot above. The hurt rate drops from 33–39% to 6–7% (real 12%).
- **Clustering sets the per-corpus pattern, not the overall WER.** Alone it barely moves WER (+0.5 to +0.6
  points), so our earlier explanation that spread-out errors raise overall WER was wrong. It does move WER
  to where the real errors are: Freq words 20–23% → 7–9% (real 3.4%), Harvard 31–34% → 44–45% (real 30%).
- **With both fixes, (b) is closest to real and closer than (a)** (7.94% vs 6.19%, real 10.77%), and its
  per-corpus WER has the real shape (Freq words 3.4% vs real 3.4%, Switchboard 6.9% vs 10.2%,
  OpenWebText 12.9% vs 14.0%). Once errors are recoverable, using the RNN's own confusions does matter,
  which is the original prediction for (b).
- **Still too easy for the 3-gram:** the truth is in the N-best list 92% of the time vs 84% real, and the
  oracle WER is half the real one (1.8% vs 3.6%). This matches the remaining renderer gap: too few other
  classes compete near the top, so the truth is too easy to find.

**Decoder ranking** (`b_rc` vs real; WER):

| decoder | real | `b_rc` | (b) |
|---|---|---|---|
| uniform 1-gram | 40.06% | 42.49% | — |
| 1-gram + OPT | 21.14% | — | — |
| 3-gram clean | 10.77% | 7.94% | 22.12% |
| 3-gram + OPT | 8.09% | — | 18.41% |

The ranking is preserved wherever both decoders were run: the 1-gram is far worse than the 3-gram on `b_rc`
as on real data, and OPT improves on the 3-gram for (a), (b) and real. On `b_rc` the 1-gram is close to
real (42.5% vs 40.1%; hurt 48% vs 43%), but the 3-gram gains more than on real data (5.4× lower WER vs
3.7×), consistent with the truth being too easy to recover. OPT on `c_rc` is in round 4 and on `b_rc` in
round 5.

## Variant (c): deletions and insertions

Variant (c) has the RNN's own mix of swaps, deletions and insertions, where `b_rc` spends the same PER on swaps
alone (`--variant c`, with `--recoverable --cluster`: `c_rc`). The comparison with `b_rc` is mainly about the kind
of error, but not purely: the clustering fit is redone, so the Gamma shape also differs (0.7 vs 1.0).

- **Rates (`indel_rates`).** Each label token is dropped with the RNN's deletion rate for its class (T, N, HH, K,
  R most often), instead of being swapped; after each label token a phoneme is inserted with the RNN's overall
  insertion rate (1.10% per label phoneme), drawn from what the RNN inserts (T, AH, N most often; counts + 0.1
  smoothing). The clustering weight multiplies all three rates.
- **Calibration.** One scale multiplies swaps, deletions and insertions together, so the RNN's split is kept.
  It came out at **1.08**, i.e. the RNN's own rates (×1.08 to make up for the error-free trials clustering
  creates) reach the real PER, whereas (b) needed ×1.55 because it had swaps only. Fitted Gamma shape 0.7;
  error-free trials 32.5% (real 30.9%).
- **Recoverable deletions and insertions.** We measured these on the real output first (`error_stats` now
  records them):
  - A deleted phoneme is not gone: its best score between the neighboring tokens has median −5.9 (10th/90th
    percentile −16.0 / −0.8), vs −17.2 for a random absent phoneme. With `--recoverable`, `render` puts a score
    drawn from these samples (`del_score`, 814) on the first frame of the token after the gap.
  - An inserted token is weak: one frame long (90% ≤ 2), and its runner-up is close behind (median −2.2 vs −8.3
    for other tokens). With `--recoverable`, inserted tokens get real lengths (`ins_run`) and runner-up
    strengths (`ins_score`, 455).

Checked locally (`c_rc`; greedy PER 10.178%, every trial at its real length, `b_rc` regenerated bit-identically):

| | real | `b_rc` | `c_rc` |
|---|---|---|---|
| swaps / deletions / insertions (% of label phonemes) | 7.11 / 1.97 / 1.10 | 10.18 / 0 / 0 | 7.43 / 1.90 / 0.85 |
| deleted phoneme's score in its gap (median) | −5.9 | — | −6.0 |
| inserted token: runner-up (median) / length | −2.2 / 1 frame | — | −2.3 / 1 frame |
| truth 2nd / in top 5 after a swap | 39.4% / 70.9% | 51.2% / 97.1% | 44.2% / 86.8% |
| error-free trials | 30.9% | 29.6% | 32.5% |
| PER Freq words / Harvard | 3.9% / 16.5% | 3.9% / 16.0% | 4.8% / 15.3% |

- The split is measured by re-aligning, which counts some insertion + deletion pairs as one swap, hence slightly
  fewer insertions than drawn.
- The deleted phoneme's score lands on a peak frame almost always (real: 80%), a small difference.
- The swap rank overshoot is smaller than in `b_rc`, but the truth is still in the top 5 more often than real.
  Part of the drop is probably the re-aligned insertion + deletion pairs, which have no swap score.

**Prediction (written before decoding):** if deletions and insertions behave like the real ones, `c_rc` should be at least as hard as
`b_rc` for the LM (a dropped phoneme has to be put back, not just swapped), moving its WER toward the real
10.8%. Colab round 3 decodes `c_rc` with the 3-gram and the 1-gram (CPU), and, if GPU time allows, `c_rc` and
`b_rc` with OPT.

## Round 3: results for variant (c)

Decoded on Colab 2026-12-06 on a CPU runtime (3-gram clean and uniform 1-gram, no OPT); the Colab `c_rc` config
matches the local one. 3-gram clean:

| posteriors | WER | hurt | helped | drift | truth in N-best | oracle WER |
|---|---|---|---|---|---|---|
| **real** | **10.77%** | 11.9% | 50.1% | 8.5% | 84.2% | 3.6% |
| (b) | 22.12% | 39.0% | 40.3% | 12.0% | 62.8% | 8.5% |
| `b_rc` | 7.94% | 8.2% | 62.1% | 10.5% | 92.2% | 1.8% |
| **`c_rc`** | **9.04%** | 8.7% | 57.2% | 10.1% | 88.9% | 3.1% |

| WER by corpus (trials) | Freq words (225) | Switchboard (1,037) | OpenWebText (80) | Harvard (45) | Random (39) |
|---|---|---|---|---|---|
| real | 3.4% | 10.2% | 14.0% | 30.3% | 40.0% |
| `b_rc` | 3.4% | 6.9% | 12.9% | 24.2% | 31.0% |
| `c_rc` | 3.6% | 8.0% | 16.0% | 22.8% | 38.5% |

| decoder | real | `b_rc` | `c_rc` | (b) |
|---|---|---|---|---|
| uniform 1-gram | 40.06% | 42.49% | 42.90% | — |
| 3-gram clean | 10.77% | 7.94% | 9.04% | 22.12% |
| 1-gram WER / 3-gram WER | 3.7× | 5.4× | 4.7× | — |

- **The prediction held in direction:** WER moves from 7.94% to 9.04%, so the gap to real shrinks from 2.8 to 1.7
  points. With the 3-gram, all six summary metrics in the first table are closer to real than `b_rc`'s.
- **It is not closer everywhere:** Harvard moves slightly away from real (45 trials), and OpenWebText goes from 1.1
  points too low to 2.0 too high (80 trials). The 1-gram WER is also slightly further off (42.9% vs 42.5%; real
  40.1%).
- **Still too easy for the 3-gram, for two visible reasons.** The truth is in the N-best list more often than real
  (89% vs 84%), and the simulated confidence does not track difficulty as it does in the RNN: from the most to the
  least confident quarter of trials, real WER goes 6.3 / 7.3 / 10.5 / 18.8%, `c_rc` only 7.5 / 8.1 / 7.8 / 12.6%.
  The renderer makes every winner equally confident whatever the trial's difficulty.

## Round 4: OPT on variant (c)

Decoded on Colab 2026-12-08 (T4 GPU, OPT-6.7B int8, same decoder settings as the earlier OPT runs) with a one-off
notebook that ran the same commands as `colab_decode.ipynb`: it regenerated `c_rc` (config identical to the
committed one), decoded, and scored only after all 1,426 trials were present. Checked locally afterwards: the
N-best lists match the round 3 decodes exactly (OPT only reorders them), and rescoring the downloaded decodes here
gives the same metrics. Results: `results/exp3/exp3_sim_c_rc_{3gram_clean,1gram}_opt-int8.json`.

| decoder | real WER | `c_rc` WER | `c_rc` − real | real hurt / helped | `c_rc` hurt / helped |
|---|---|---|---|---|---|
| uniform 1-gram | 40.06% | 42.90% | +2.8 | 43.1% / 21.0% | 50.1% / 24.3% |
| 1-gram + OPT | 21.14% | 25.02% | +3.9 | 30.0% / 34.2% | 34.8% / 34.6% |
| 3-gram clean | 10.77% | 9.04% | −1.7 | 11.9% / 50.1% | 8.7% / 57.2% |
| 3-gram + OPT | **8.09%** | **7.40%** | −0.7 | 7.3% / 55.1% | 5.3% / 60.3% |

- **The four-decoder ranking is reproduced:** 1-gram > 1-gram + OPT > 3-gram > 3-gram + OPT on both, and OPT helps
  with both n-gram LMs, as on real output.
- **OPT's gain is smaller on simulated data,** as it was for (a) and (b): it removes 18% of the 3-gram's errors vs
  25% real (−1.6 vs −2.7 points), and 42% vs 47% of the 1-gram's (−17.9 vs −18.9 points). A plausible reason is the
  one above: with the truth in the N-best list more often, the 3-gram already picks it more often, leaving OPT less
  to fix.
- **The error in absolute WER depends on the decoder:** simulated output is too easy with the 3-gram (−1.7, −0.7
  with OPT) but too hard with the 1-gram (+2.8, +3.9 with OPT). The steps between decoders are therefore distorted:
  1-gram + OPT to 3-gram is 10.4 points real but 16.0 simulated.
- **The confidence pattern is still flatter than real** with OPT: WER by confidence quarter 5.7 / 6.6 / 6.6 / 10.5%
  vs real 4.4 / 5.5 / 7.7 / 14.6%.
- **On random word sequences the OPT decode's errors are again more fluent than the truth,** as on real output:
  GPT-2 fluency gain +1.16 nats/token (95% CI +0.58 to +1.72, n = 31) vs real +0.99 (+0.52 to +1.48, n = 37).

## Round 5: OPT on variant (b) with both fixes

Run by Charlie on 2026-12-09 on a local RTX 3080 (WSL2, `b2txt25_lm`, OPT-6.7B int8, same decoder settings) from
`exp3-sim-posteriors` at 21c6232. `b_rc` and `c_rc` were regenerated there with the same configs as the committed
ones (same scale, greedy PER 10.178%). Each decode was scored with `--override` against its own simulated file. As a
check, `c_rc` was also decoded with OPT on this machine: 7.37% (3-gram) and 25.00% (1-gram), within 0.03 points of
round 4. Small differences are expected from int8 OPT on a different GPU. Results:
`results/exp3/exp3_sim_b_rc_{3gram_clean,1gram}_opt-int8.json`.

| decoder | real WER | `b_rc` WER | `b_rc` − real | real hurt / helped | `b_rc` hurt / helped |
|---|---|---|---|---|---|
| uniform 1-gram | 40.06% | 42.49% | +2.4 | 43.1% / 21.0% | 48.1% / 26.4% |
| 1-gram + OPT | 21.14% | 24.79% | +3.7 | 30.0% / 34.2% | 33.4% / 38.9% |
| 3-gram clean | 10.77% | 7.94% | −2.8 | 11.9% / 50.1% | 8.2% / 62.1% |
| 3-gram + OPT | **8.09%** | **5.29%** | −2.8 | 7.3% / 55.1% | 3.8% / 65.6% |

- **The four-decoder ranking is reproduced for `b_rc` too:** 1-gram > 1-gram + OPT > 3-gram > 3-gram + OPT.
- **OPT's gain on the 3-gram matches the real gain in points** (−2.65 vs −2.68), unlike `c_rc` (−1.6). In
  relative terms it is larger than real (33% of the 3-gram's errors vs 25%). On the 1-gram it is −17.7 points (42%),
  close to `c_rc`.
- **The absolute error is again in opposite directions:** too hard with the 1-gram (+2.4, +3.7 with OPT) and too
  easy with the 3-gram (−2.8 with and without OPT). The step from 1-gram + OPT to 3-gram is 16.9 points, against
  10.4 real.
- **The confidence pattern is flatter than real:** with 3-gram + OPT, WER by confidence quarter is
  3.5 / 5.1 / 5.5 / 6.8%, against 4.4 / 5.5 / 7.7 / 14.6% real.
- **On random word sequences the 3-gram + OPT errors are more fluent than the truth,** as on real output:
  +0.61 nats/token (95% CI +0.13 to +1.15, n = 30).

## Answer to Q2

**Partly.** Errors that only match the RNN's PER, even with its own confusions, give twice the real
WER and are not a usable stand-in. Adding properties measured on the real output brings the 3-gram WER to 9.04% vs
10.77% (7.40% vs 8.09% with OPT) and reproduces the ranking of all four decoders:

1. the correct phoneme stays close behind a wrong winner: by far the largest effect, it sets the WER level;
2. errors concentrate in hard trials: little effect on overall WER, but it gives the per-corpus pattern;
3. the RNN's own confusions, and its mix of swaps, deletions and insertions: each a smaller step toward real.

So simulated posteriors are good enough to rank decoders that differ a lot, but not to predict absolute WER (off by
0.7 to 3.9 points, in a direction that depends on the decoder) or the size of a small gain: OPT's 2.7-point gain on
the 3-gram shows up as 1.6. Decoders that differ by a few points should be compared on real output.

**Limitations to report:**

- One seed per variant, so the 1.1-point step from `b_rc` to `c_rc` has no measured seed-to-seed spread.
- The error statistics come from the val split, which is also the evaluation split (aggregates only).
- OPT was run on (a), (b), `b_rc` and `c_rc`, not on the single-fix versions, so the four-decoder ranking is
  complete for `b_rc` and `c_rc`.
- The two fixes were designed after seeing the (a)/(b) results, though their values come from the real posteriors
  and were not tuned to WER.

## Figures

`python experiments/exp3_simulated_posteriors/make_figures.py` builds these from the committed JSONs in `results/`
(needs matplotlib; no decoding). Each is saved in `figures/` as a PDF for the report and a PNG with larger text for
slides.

| figure | shows | point to make |
|---|---|---|
| `exp3_simulator_diagram` | the real and simulated paths into the same decoder, with `c_rc`'s WER ("the cat" is a made-up example) | the simulator replaces the brain signals and RNN, using statistics measured on the RNN's real output |
| `exp3_wer_by_variant` | 3-gram WER of (a), (b), `a_rc`, `b_rc`, `c_rc` against real (10.77%) | matching PER alone doubles WER; the fixes bring it below real, and `c_rc` is closest |
| `exp3_wer_by_confidence` | 3-gram WER by confidence quarter, real vs `c_rc` | simulated confidence tracks difficulty less than the RNN's, one reason Q2 is only "partly" |
| `override_helped_hurt` | trials helped and hurt by each Exp 1 decoder on the real output | all change about 8.5% of phonemes, but stronger LMs change them in the right direction |

All simulated versions have the same PER as the RNN (10.18%). The confidence quarters are each file's own mean-entropy
quartiles. The single-fix versions (`a_r`, `a_c`, `b_r`, `b_c`) are left out of the figure; see Round 2.

## Next steps

1. ~~Corruption: (a) uniform and (b) confusion-matrix substitutions, calibrated to 10.18%.~~ Done.
2. ~~Save each variant in the `val.npz` format~~ (`scripts/simulate_posteriors.py`). Done.
3. ~~Decode (a) and (b) on Colab, 3-gram clean with and without OPT~~ and 4. ~~score with `--override`
   and compare with real~~. Done; see Results.
5. ~~Fix the two gaps above and decode them~~. Done; see Round 2.
6. ~~If GPU time allows: OPT on `c_rc` (3-gram first, then 1-gram) to complete the four-decoder ranking~~. Done;
   see Round 4.
7. ~~Variant (c): insertions and deletions at the measured rates; decode and compare~~. Done; see Round 3.
8. Optional: reduce the rank overshoot (stronger competing classes on swapped frames) and re-check WER.
