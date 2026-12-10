# Experiment 4b: language model contribution under electrode degradation

## Setup

We decoded the cached RNN logits from all 43 degradation runs. The runs cover a clean reference plus 8 to 192 of 256 electrodes either zeroed ("dead") or kept at 30% signal plus Gaussian noise ("noisy"), with 3 random electrode sets per level. All numbers are on the validation split (1,426 sentences). The neural stage is frozen; only the language stage varies.

**Decoder.** A lexicon-constrained CTC beam search (flashlight-text) over the phoneme posteriors, with a CMUdict pronunciation lexicon. Validation sentences were not used to build the lexicon. Two n-gram language models:

| | 3-gram | 5-gram |
|---|---|---|
| Source | LibriSpeech, pruned (1e-7) | SpeechBrain English 5-gram |
| Lexicon | 66,210 words | 77,379 words |
| Reference words not in lexicon | 0.28% | 0.13% |

**Sweep.** We swept the language model weight over {0, 0.5, 1, 1.5, 2, 3, 4, 6} crossed with a word insertion score over {-1, 0, 1, 2}. Weight 0 is the no-LM condition: the decoder outputs dictionary words with no language prior.

**Tuning.** Weights were chosen on one half of the trials and scored on the other half (2-fold), so no reported WER is tuned on the trials it scores.

**Scoring.** Words are compared in upper case with punctuation and apostrophes removed (DON'T = DONT), because the 5-gram stores contractions without apostrophes. Both models are scored the same way.

This decoder is weaker than the competition pipeline (larger 5-gram plus OPT rescoring). Clean WER is **13.9%** (3-gram) and **13.3%** (5-gram), against the 6.70% Kaggle baseline. The comparisons below are between conditions under one fixed decoder, not against the leaderboard.

## Results (3-gram; the 5-gram gives the same picture, see finding 6)

| Electrodes affected | Dead: PER | Dead: WER, no LM | Dead: WER, LM | Dead: LM gain | Noisy: PER | Noisy: WER, LM | Noisy: LM gain |
|---|---|---|---|---|---|---|---|
| 0   | 10.2 | 44.2 | 13.9 | 30.3 | 10.2 | 13.9 | 30.3 |
| 8   | 10.8 | 45.1 | 14.8 | 30.3 | 10.5 | 14.4 | 30.3 |
| 16  | 11.5 | 45.8 | 15.5 | 30.3 | 10.8 | 14.8 | 30.5 |
| 32  | 12.5 | 47.4 | 16.7 | 30.7 | 11.2 | 15.1 | 30.9 |
| 64  | 16.9 | 53.0 | 22.7 | 30.3 | 12.7 | 17.0 | 30.9 |
| 96  | 20.6 | 58.0 | 28.2 | 29.8 | 13.6 | 18.0 | 31.0 |
| 128 | 27.2 | 65.9 | 38.3 | 27.6 | 15.1 | 20.6 | 30.9 |
| 192 | 53.0 | 88.4 | 75.7 | 12.7 | 19.4 | 26.9 | 29.8 |

All values are %, as the mean of 3 electrode sets. LM gain = WER without the LM − WER with it, in percentage points. Figures: `figures/lm3/` and `figures/lm5/` (`fig3_wer_vs_lm_weight`, `fig4_optimal_lm_weight`, `fig5_per_vs_wer`).

**1. The best LM weight does not climb with damage.**
- With the 3-gram, the best weight is 3 on clean data, 3.5–3.7 at 8–16 affected electrodes, and 4 from 32 up (3.8 at 192 dead).
- With the 5-gram, it is 3.5 on clean data and 4 from 32 up.
- Over the same range, phoneme error rises fivefold (10.2% to 53.0%).
- So the weight does not track the information lost, which rules out the "climbs smoothly" outcome.
- Caveat: the grid has no points between 4 and 6. A finer grid is needed before calling the optimum flat rather than slowly rising.

**2. The LM's contribution holds steady, then collapses.**
- The LM removes about 30 WER points while phoneme error stays below about 20%.
- Past that, its gain falls: 27.6 points at 128 dead electrodes, and 12.7 at 192.
- As a share of the errors it could fix, the gain drops from 69% (clean) to 42% (128 dead) to 14% (192 dead).
- This matches the second outcome in the proposal: past a point, no LM weight recovers intent.

**3. The LM's contribution depends on phoneme error, not on how channels failed.**
- 192 noisy electrodes (PER 19.4%) and 96 dead ones (PER 20.6%) give the same LM gain: 29.8 vs 29.8 points.
- 128 noisy (PER 15.1%) vs 64 dead (PER 16.9%): 30.9 vs 30.3.
- Noisy channels look benign only because they cost less phoneme accuracy per electrode.

**4. The posteriors stay confident as they become wrong.**
- Mean per-frame posterior entropy goes from 0.03 to 0.05 nats (maximum ln 41 ≈ 3.7), while phoneme error climbs from 10% to 53%.
- This fits the overconfidence hypothesis: dead channels produce confidently wrong posteriors rather than uncertain ones. That would explain why raising the LM weight does not help.
- Caveat: this average includes blank frames, which are confidently predicted, so it understates uncertainty on phoneme frames. Entropy on non-blank frames is the right follow-up.

**5. Random-word control (3-gram, dead electrodes).**

| Corpus | Clean: no LM | Clean: LM | Clean: gain | 128 dead: no LM | 128 dead: LM | 128 dead: gain |
|---|---|---|---|---|---|---|
| Random words | 48.5 | 35.5 | 13.0 | 88.3 | 78.7 | 9.7 |
| Switchboard  | 44.4 | 13.8 | 30.7 | 65.0 | 36.7 | 28.3 |
| Frequent words | 38.3 | 4.9 | 33.4 | 64.1 | 34.0 | 30.1 |

- On random-word sentences the LM fixes far less: 27% of no-LM errors on clean data, against 69% on Switchboard.
- Its net gain on random words is still positive at every level, and nearly zero at 192 dead (2.7 points).
- So, at a weight tuned on all corpora, we see no *net* override. Aggregate WER can still hide words the LM fixed alongside words it replaced; separating the two needs word-level alignment.

**6. A higher-order n-gram helps only when the neural evidence is good.**

| Electrodes dead | 3-gram WER | 5-gram WER | 5-gram advantage |
|---|---|---|---|
| 0   | 13.9 | 13.3 | 0.5 |
| 64  | 22.7 | 22.4 | 0.3 |
| 128 | 38.3 | 38.2 | 0.1 |
| 192 | 75.7 | 75.7 | 0.0 |

- The 5-gram's small edge shrinks to nothing as channels die. A stronger LM cannot recover what the phoneme evidence lost.
- Findings 1–5 hold under both models, so they do not depend on n-gram order.

**7. Comparison with Willett 2023 electrode scaling.**
- Doubling the live electrodes multiplies WER (with the LM) by 0.51 (64 to 128 live) and 0.36 (128 to 256 live). The 5-gram gives 0.50 and 0.35.
- Willett's retrained models gave 0.57 per doubling.
- Our test-time curve is steeper, especially at the high end. This fits "lost channels it depends on" rather than "never learned those channels". The decoders differ, so compare only the ratios.

**8. A transformer LM (GPT-2) helps on average but overrides random-word sentences.**

Setup: the 3-gram beam search (weight 4, beam 100) keeps its 10 best distinct sentences per trial. GPT-2 small (124M) scores each one. The final choice maximizes the first-pass score plus α × GPT-2 log-probability plus β × length, with α and β tuned 2-fold as before. Dead electrodes only, 3 electrode sets per level. The 3-gram is the first pass because its vocabulary keeps apostrophes, which GPT-2 needs. Figure: `figures/gpt2/fig6_gpt2.png`.

| Dead electrodes | 3-gram | + GPT-2 | GPT-2 gain | Best of 10 | Sentences changed | Helped | Hurt |
|---|---|---|---|---|---|---|---|
| 0   | 13.7 | 11.7 | 2.0 | 9.5  | 28.0% | 14.5% | 2.8% |
| 32  | 16.3 | 14.1 | 2.2 | 11.6 | 36.4% | 17.4% | 3.9% |
| 64  | 22.3 | 19.9 | 2.4 | 16.9 | 44.3% | 18.5% | 4.6% |
| 96  | 27.7 | 25.3 | 2.3 | 21.9 | 49.5% | 18.6% | 5.4% |
| 128 | 37.7 | 35.9 | 1.8 | 31.7 | 55.9% | 16.4% | 6.2% |
| 192 | 75.4 | 74.7 | 0.7 | 69.9 | 42.6% | 7.5%  | 3.7% |

WER in %. "Changed" = GPT-2 picked a different sentence than the 3-gram. "Helped" and "Hurt" = sentences whose word errors went down or up.

- **Average gain matches the field.** GPT-2 cuts clean WER by 2.0 points (13.7% → 11.7%), similar to the 2.7 points a teammate measured for OPT rescoring on the repo's 3-gram.
- **First evidence of net override.** On random-word sentences, GPT-2 makes WER *worse* at every damage level: 37.0% → 39.5% on clean data, and worse at all 8 levels. On clean data it hurts 18% of random-word sentences and helps 5%. On every other corpus it helps more than it hurts. The n-gram models never showed a net override; the stronger LM does.
- **As channels die, GPT-2 replaces more and corrects less.** The share of sentences it changes rises from 28% to 56% (clean to 128 dead). The share of its changes that were improvements falls from 52% to 29%, and to 18% at 192 dead. Helped-to-hurt ratio falls from 5.2:1 to 2.7:1 (128 dead) to 2.0:1 (192 dead).
- **Its gain collapses at the same point as the n-gram's.** GPT-2 still adds about 2 points up to 96 dead electrodes, then 1.8 at 128 and 0.7 at 192. The tuned GPT-2 weight α rises from 1.25 (clean) to about 1.9 (8–96 dead), then drops to 0.5 at 192 dead. That is tuning backing off a model that has stopped helping.
- **Rescoring is limited by the candidates.** Even picking the best of the 10 candidates perfectly would only reach 9.5% (clean) and 69.9% (192 dead). When the beam search never proposes the right sentence, no rescorer can recover it.

## Limitations

- **Weaker LM than the competition pipeline.** Clean WER is about 2x the baseline. A teammate's decoder using the repo's 3-gram reaches 10.8% on the same clean output, so our absolute numbers are not comparable to theirs.
- **Lenient scoring.** Apostrophes are ignored, so ITS and IT'S count as the same word.
- **Coarse weight grid near the optimum** (3, 4, 6).
- **One weight per damage level, tuned over all corpora.** No per-corpus tuning.
- **Homophones.** The decoder holds at most 6 words per pronunciation, so a few rare sound-alike words can never be output.
- **Entropy includes blank frames.** Bias and variance of the posteriors are not yet separated.
- **Simulated damage is not calibrated** against real late sessions.
- **Validation split only.** The official test labels are not public.
- **GPT-2 rescoring setup is small.** GPT-2 small (124M), top-10 candidates, a fixed first-pass weight, and dead electrodes only.
- **The random-word corpus is small:** 39 sentences per run, 117 per damage level. The override finding is consistent across all 8 levels, but each level's number is noisy.
