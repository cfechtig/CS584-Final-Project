# Phoneme-to-Text Decoding for Intracortical Speech BCIs (CS 584)

Proposal: [`proposal/proposal.tex`](proposal/proposal.tex). Upstream code and pretrained RNN:
[`nejm-brain-to-text/`](nejm-brain-to-text) (git submodule, Card et al. 2024).

## Layout

```
b2t/                 shared Python package: paths, data loading, RNN inference, metrics, n-gram decoding
scripts/             pipeline entry points (rnn_inference -> ngram_decode -> evaluate)
experiments/expN_*/  one folder per experiment: its own code, notebooks, README with how to reproduce
results/             small metric summaries (JSON/CSV) that back numbers in the report. Committed.
envs/                environment setup scripts
nejm-brain-to-text/  upstream repo, pinned commit. Do not edit (see "Upstream code").
outputs/             large generated files (logits, n-best lists). Git-ignored.
proposal/            LaTeX proposal
```

## Setup

```bash
git clone --recurse-submodules https://github.com/cfechtig/CS584-Final-Project.git
# already cloned without the submodule?  git submodule update --init
```

**Windows:** if git has `core.autocrlf=true` (the Git for Windows default), it converts the n-gram LM's
`words.txt` to CRLF and the Kaldi decoder fails with `SymbolTable::ReadText: Bad non-negative integer`.
Turn it off for the submodule only and re-checkout:

```bash
cd nejm-brain-to-text && git config core.autocrlf false && git rm -q --cached -r . && git reset -q --hard
```

`git reset --hard` here only rewrites upstream's tracked files; the ignored `data/` folder is untouched.

**Data.** Download from [Dryad](https://datadryad.org/stash/dataset/doi:10.5061/dryad.dncjsxm85)
(`t15_copyTask_neuralData.zip`, `t15_pretrained_rnn_baseline.zip`, `t15_copyTaskData_description.csv`)
and extract into `nejm-brain-to-text/data/`, so you have:

```
nejm-brain-to-text/data/
├── t15_copyTaskData_description.csv
├── t15_copyTask_neuralData/hdf5_data_final/t15.2023.08.11/ ...
└── t15_pretrained_rnn_baseline/checkpoint/{args.yaml,best_checkpoint}
```

That folder is ignored by upstream's own `.gitignore`, so it never shows up in `git status`. Data
elsewhere? Set `B2T_DATA_DIR` (or `B2T_HDF5_DIR`, `B2T_RNN_MODEL_DIR`); see [`b2t/paths.py`](b2t/paths.py).

**Environments.** Two conda envs, as upstream, because the n-gram decoder needs old torch and Linux:

| env | for | OS | setup |
|---|---|---|---|
| `b2txt25` | RNN inference, evaluation, most experiment code | any | `bash envs/setup_rnn_env.sh` |
| `b2txt25_lm` | WFST n-gram decoding (OPT rescoring supported, not yet used) | Linux / WSL2 | `sudo apt-get install -y build-essential cmake`, then `bash envs/setup_lm_env.sh` |

Only the person producing n-best lists needs `b2txt25_lm`. Everyone else works from cached files.

## Pipeline

```bash
# 1. RNN posteriors (b2txt25, ~1 min on GPU) -> outputs/logits/val.npz
python scripts/rnn_inference.py --split val

# 2. n-gram beam search (b2txt25_lm) -> outputs/decodes/val__1gram.jsonl
python scripts/ngram_decode.py --logits outputs/logits/val.npz --lm 1gram

# 3. score (either env) -> results/<name>.json
python scripts/evaluate.py outputs/decodes/val__1gram.jsonl --save exp1_1gram
```

File formats:
- `outputs/logits/*.npz`: per-trial RNN logits (classes in `b2t.phonemes.LOGIT_TO_PHONEME` order) plus
  metadata (`key`, `session`, `block`, `trial`, `corpus`, `sentence`, `phonemes`). Read with
  `b2t.logits_io.LogitsFile`. Trial `key` = `session/bNN/tNNN` joins everything across experiments.
- `outputs/decodes/*.jsonl`: one record per trial: metadata, `best`, and `nbest` =
  `[{sentence, ac, ngram, llm, total}, ...]` sorted by `total`. Run settings in the sibling `.config.json`.

The split is always **val** (1,426 trials, 41 sessions); test has no labels.

## Baseline numbers (val)

| system | WER | source |
|---|---|---|
| RNN greedy, no LM | PER 10.18% | `scripts/rnn_inference.py` (upstream log: 10.10%) |
| Upstream released predictions (`rnn_baseline_submission_file_valsplit.csv`) | 6.32% | `results/exp1_upstream_reference_csv.json` |
| 1-gram WFST | 40.06% | `results/exp1_1gram.json` |
| 1-gram WFST + OPT-6.7B (int8) | 21.14% | `results/exp1_1gram_opt-int8.json` |

See [`experiments/exp1_ngram_baselines`](experiments/exp1_ngram_baselines) for the n-gram rows.

## Working conventions

- **Branches + PRs.** Work on `expN-<topic>` branches; open a PR into `main`, one teammate reviews.
  Don't push directly to `main`.
- **Where code goes.** Experiment-specific code lives in `experiments/expN_*/`. Anything a second
  experiment would import (loaders, metrics, decoders) goes in `b2t/` with a short docstring.
  Scripts and notebooks import from `b2t`; run them from the repo root (`pip install -e .` once per env
  lets you `import b2t` from anywhere, including notebooks).
- **Paths.** Never hard-code absolute paths; use `b2t.paths` or CLI arguments.
- **Outputs vs results.** Large/regenerable files go in `outputs/` (ignored). Numbers that appear in
  the report go in `results/` as JSON/CSV, produced by a script, with the command in the experiment
  README. Share big outputs (e.g. n-best lists) via the team Drive, not git.
- **Notebooks.** Fine for exploration; clear outputs before committing (`jupyter nbconvert --clear-output`).
  Anything that produces a reported number should be a script.
- **Randomness.** Seed anything stochastic (noise simulation, degradation) and record the seed in the
  output config.

## Upstream code

`nejm-brain-to-text` is a submodule pinned to a specific upstream commit. We **wrap** it (`b2t/rnn.py`,
`b2t/ngram.py`) rather than editing it, so it stays identical for everyone. If a change to upstream
code is ever unavoidable: fork it to the team's GitHub, point `.gitmodules` at the fork, and commit
there. To move to a newer upstream commit: `cd nejm-brain-to-text && git pull origin main && cd .. &&
git add nejm-brain-to-text`, in its own PR.
