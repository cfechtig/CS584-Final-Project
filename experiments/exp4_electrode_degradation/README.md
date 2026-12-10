# Experiment 4: simulated electrode degradation (Q3) — Smit

Damage the neural features at test time, re-run the frozen pretrained RNN, and measure how much the
language model contributes at each damage level. Write-up: `final/final.tex`, Experiment 4 sections;
longer notes on the LM sweeps in [`results_lm.md`](results_lm.md).

## Damage model

`degradation.py`. Electrode `k` owns feature columns `k` (threshold crossings) and `k+256` (spike-band
power); both are damaged. Two failure types:

- **dead** (`kill`): both columns set to 0. The features are z-scored, so 0 asserts average activity.
- **noisy** (`corrupt`): both columns scaled by 0.3, plus Gaussian noise (σ = 0.5, z-score units).

Electrodes fail at **random** (3 seeds per level) or **clustered** by array (64 electrodes per array,
blocks for ventral 6v, area 4, 55b, dorsal 6v). The failed set is fixed per run; the noise is drawn fresh
per trial. Tests: `python test_degradation.py`.

## Pipeline

Scripts run from this folder. They call the upstream repo at `~/b2t/nejm-brain-to-text` directly (see
`smoke.py`) rather than the `b2t` package; jobs ran on the Jarvis cluster (`sbatch/`).

| step | script | output |
|---|---|---|
| RNN inference on damaged input | `run_inference.py` (`sbatch/infer.sbatch`) | `cache/<tag>.npy`: float16 logits per val trial |
| greedy PER, entropy | `per.py` | printed |
| LM-weight sweep | `lm_sweep.py` (`sbatch/lm.sbatch`, `sbatch/lm5.sbatch`; setup in `sbatch/lm_setup.sh`) | one CSV per run: (trial, weight, word score) |
| sweep summary | `lm_summary.py` | `results/exp4/lm3/`, `results/exp4/lm5/` |
| GPT-2 rescoring of the 10-best | `lm_rescore.py` | one CSV per run: (trial, candidate) |
| rescoring summary | `rescore_summary.py` | `results/exp4/gpt2/` |
| report figure | `make_figures.py` (from the repo root) | `final/figures/exp4_lm_gain.pdf` |
| CE retraining (exploratory) | `CE_alignment.py`, `train_ce.py` | frame labels; CE and CTC checkpoints |

Run tags are `{kill|corrupt}_{random|clustered}_n{N}_{s<seed>|a<array>}`.

**Decoder.** Lexicon-constrained CTC beam search (flashlight-text, beam 50) over the RNN's phoneme
log-probabilities. Lexicon: CMUdict words that are in the LM's vocabulary (validation sentences not used).
LMs: the LibriSpeech pruned 3-gram (`3-gram.pruned.1e-7`, OpenSLR 11) and the SpeechBrain English 5-gram.
Grid: LM weight {0, 0.5, 1, 1.5, 2, 3, 4, 6} × word score {−1, 0, 1, 2}; weight 0 is the no-LM decode.
Weights are chosen on even trials and scored on odd ones, and vice versa. Words are compared upper-case
without punctuation or apostrophes. This decoder is weaker than the team's WFST + OPT pipeline
(13.9% clean WER vs. 10.77% for the shared 3-gram), so compare conditions within it, not across.

**GPT-2 rescoring.** The 3-gram search (weight 4, beam 100) keeps the 10 best distinct sentences per trial;
GPT-2 small scores each; the choice maximizes pass-1 score + α·GPT-2 log-prob + β·length, with α, β tuned
2-fold. Dead electrodes only.

## Committed results

`results/exp4/{lm3,lm5,gpt2}/`: `summary_runs.csv` (one row per run), `summary_by_level.csv` (mean over
electrode sets) and `summary_by_corpus.csv`. The per-trial CSVs (~300 MB per LM) and cached logits (~1 GB)
are not committed; `HF_README.md` describes the logits bundle.

## Not done

Calibration of the damage against real late sessions, and testing the CE/CTC retrained decoders under damage.
