# Experiment 4: simulated electrode degradation (Q3) — Smit

Degrade the neural features (silence electrodes, scale down spikes / spike-band power, add noise),
re-run the frozen RNN, and decode with every decoder.

**Hook:** `b2t.rnn.PretrainedRNN.run(trials, transform=fn)` where `fn(trial) -> features (T, 512)`.
Feature layout: 0–255 threshold crossings, 256–511 spike-band power; within each, 64-electrode
blocks for ventral 6v, area 4, 55b, dorsal 6v (see upstream README).
**Outputs:** one logits file per condition, e.g. `outputs/logits/val__silence-0.25__seed0.npz`, then
`scripts/ngram_decode.py` / `scripts/evaluate.py` as usual.
