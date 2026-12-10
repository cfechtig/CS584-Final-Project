---
license: other
pretty_name: CS584 brain-to-text electrode degradation
tags:
- brain-computer-interface
- speech-decoding
- electrode-degradation
---

# CS584 brain-to-text: Experiment 4 electrode degradation artifacts

Cached outputs for a course project on phoneme-to-text decoding for intracortical speech BCIs, built on the T15 Brain-to-Text '25 data and pretrained RNN from [Card et al. 2024](https://www.nejm.org/doi/full/10.1056/NEJMoa2314132). Experiment 4 applies simulated electrode failures to real recordings at test time, then runs the frozen RNN on the damaged input. The neural recordings are real; only the damage is simulated.

| path | what |
|---|---|
| `cache/kill_random_n0_s0.npy` | clean reference: RNN logits for the 1,426 val-split trials with no damage |
| `cache/kill_random_n{N}_s{S}.npy` | N randomly chosen electrodes zeroed; 3 random electrode sets per level (21 files) |
| `cache/kill_clustered_n{N}_a{A}.npy` | N electrodes zeroed in order, starting at array A and spilling into the next (28 files) |
| `cache/corrupt_random_n{N}_s{S}.npy` | N randomly chosen electrodes kept at 30% signal plus Gaussian noise (sigma 0.5, z-score units); same electrode sets as the zeroed runs (21 files) |

`N` is 8, 16, 32, 64, 96, 128 or 192 of 256 electrodes; `S` is seed 0, 1 or 2; `A` is array 0 to 3. Each electrode owns two feature columns (threshold crossings and spike-band power), and both are damaged.

Each file is a pickled NumPy array with one record per trial: `session`, `corpus`, `sentence`, `logits` (float16, frames x 41 classes) and `true_phonemes`. Load with `np.load(path, allow_pickle=True)`.

## Results

Validation phoneme error rate from greedy decoding, with no language model. Clean baseline: 10.19%.

| electrodes affected | zeroed | 30% signal + noise |
|---|---|---|
| 8 | 10.83% | 10.51% |
| 16 | 11.46% | 10.76% |
| 32 | 12.48% | 11.16% |
| 64 | 16.86% | 12.73% |
| 96 | 20.62% | 13.57% |
| 128 | 27.20% | 15.06% |
| 192 | 52.97% | 19.43% |

Each value is the mean of 3 random electrode sets.

| array | error with this array zeroed (64 dead) | error with only this array left (192 dead) |
|---|---|---|
| 0 | 25.64% | 45.15% |
| 1 | 16.16% | 60.49% |
| 2 | 27.82% | 55.80% |
| 3 | 11.14% | 79.77% |

## Reproduce

Run from the project root on Jarvis, with the T15 data and pretrained RNN in place:

```bash
sbatch sbatch/infer.sbatch                                  # clean reference
N=64 SEED=0 sbatch sbatch/infer.sbatch                      # zeroed, random electrodes
N=64 SEL=clustered ARRAY=2 sbatch sbatch/infer.sbatch       # zeroed, one array
N=64 FAIL=corrupt SEED=0 sbatch sbatch/infer.sbatch         # 30% signal + noise
python per.py cache/kill_random_n0_s0.npy                   # score one run
```

## Limits

- Damage covers all validation sessions, not only early ones, and is not yet calibrated against real late sessions.
- These are phoneme errors only. Word error under the language-model decoders has not been measured on this data.
- The noisy condition is one setting (30% signal, sigma 0.5), so its numbers depend on that choice.
- Word-level and calibration results for retrained decoders are not part of these artifacts.

Logits and labels are derived from the T15 dataset on [Dryad](https://doi.org/10.5061/dryad.dncjsxm85); see its license for terms.
