# Experiment 3: simulated posteriors (Q2) — Kenneth

Build synthetic CTC posteriors from ground-truth phonemes ((a) uniform substitutions, (b) RNN
confusion-matrix substitutions, (c) + insertions/deletions/blank timing) and test whether they
reproduce the WER and decoder ranking seen on real posteriors.

**Inputs:** `outputs/logits/val.npz` (real posteriors + ground-truth phonemes via
`LogitsFile.phoneme_ids(i)`; the confusion matrix can be estimated from the greedy decode).
**Outputs:** save simulated posteriors with `b2t.logits_io.save_logits` (same format, log-probabilities
over the 41 classes) so they go through `scripts/ngram_decode.py` and `scripts/evaluate.py` unchanged.
Seed every simulation and record the seed.
