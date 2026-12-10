# Phoneme-to-Text Decoding for Intracortical Speech BCIs (CS 584)

Proposal: [`proposal/proposal.tex`](proposal/proposal.tex). Upstream code and pretrained RNN:
[`nejm-brain-to-text/`](nejm-brain-to-text) (git submodule, Card et al. 2024).

## Layout

```
b2t/                 shared Python package: paths, data loading, RNN inference, metrics, n-gram decoding
scripts/             pipeline entry points (rnn_inference -> ngram_decode -> evaluate)
notebooks/           explanatory notebooks (start with pipeline_walkthrough.ipynb)
experiments/expN_*/  one folder per experiment: its own code, notebooks, README with how to reproduce
results/             small metric summaries (JSON/CSV) that back numbers in the report. Committed.
envs/                environment setup scripts
nejm-brain-to-text/  upstream repo, pinned commit. Do not edit (see "Upstream code").
outputs/             large generated files (logits, n-best lists). Git-ignored.
proposal/            LaTeX proposal
midterm/             LaTeX midterm report (+ figures/make_figures.py)
final/               LaTeX final report. Open slots: search final.tex for `\fillin{YourName}`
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
| `b2txt25` | RNN inference, evaluation, most experiment code, LaTeX reports | any | `bash envs/setup_rnn_env.sh` |
| `b2txt25_lm` | WFST n-gram decoding + OPT-6.7B rescoring | Linux / WSL2 / Colab | `sudo apt-get install -y build-essential cmake`, then `bash envs/setup_lm_env.sh` |

Only people decoding new logits (Exp 3/4) need `b2txt25_lm` plus the prebuilt LM folder in
`nejm-brain-to-text/data/ngram_lms/`. Rebuilding LMs additionally needs `bash envs/build_lm_tools.sh`.
Exp 2 works from the published N-best files.

**Reports (LaTeX).** `b2txt25` includes [Tectonic](https://tectonic-typesetting.github.io), so no TeX
install or Overleaf is needed. Already have the env? `conda install -n b2txt25 -c conda-forge tectonic=0.17.0`.

```bash
conda activate b2txt25
cd final && tectonic final.tex            # -> final.pdf (runs BibTeX itself; first build downloads packages)
python final/figures/make_figures.py      # from the repo root: rebuild report figures from results/*.json
```

**Baseline artifacts.** The val logits, every N-best decode, and the prebuilt baseline LM are on Hugging Face
([`chafec/cs584-b2t-baseline`](https://huggingface.co/datasets/chafec/cs584-b2t-baseline), public). Fetch
them into the right folders with:

```bash
python scripts/hf_baseline.py fetch        # logits + N-best decodes (~120 MB): enough for Exp 2
python scripts/hf_baseline.py fetch --lm   # + baseline LM (2.1 GB): needed to decode new logits (Exp 3/4)
```

## Pipeline

```bash
# 1. RNN posteriors (b2txt25, ~1 min on GPU) -> outputs/logits/val.npz
python scripts/rnn_inference.py --split val

# 2. n-gram beam search + OPT (b2txt25_lm) -> outputs/decodes/val__owt2_3gram_1pct_clean_p1e-8_opt-int8.jsonl
python scripts/ngram_decode.py --logits outputs/logits/val.npz --lm owt2_3gram_1pct_clean_p1e-8 --opt int8

# 3. score (either env) -> results/<name>.json
python scripts/evaluate.py outputs/decodes/val__owt2_3gram_1pct_clean_p1e-8_opt-int8.jsonl --overlap --save <name>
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
| uniform 1-gram WFST (ships with upstream) | 40.06% | `results/exp1_1gram.json` |
| 3-gram WFST, OpenWebText2 1%, val sentences removed | 10.77% | `results/exp1_owt2_3gram_1pct_clean.json` |
| **3-gram WFST (clean) + OPT-6.7B int8: the baseline for Exp 2–4** | **8.09%** | `results/exp1_owt2_3gram_1pct_clean_opt-int8.json` |
| same, LM with paper-like val-sentence exposure ("as-is") | 7.69% | `results/exp1_owt2_3gram_1pct_asis_opt-int8.json` |

See [`experiments/exp1_ngram_baselines`](experiments/exp1_ngram_baselines) for why we use a proxy 3-gram,
the val/LM-corpus overlap, resource needs, and how to decode your own logits with the baseline LM.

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
  README. Share big outputs (e.g. n-best lists) via the Hugging Face repo (`scripts/hf_baseline.py`), not git.
- **Notebooks.** Fine for exploration; clear outputs before committing (`jupyter nbconvert --clear-output`).
  Anything that produces a reported number should be a script. Exception: walkthroughs in `notebooks/`
  keep their outputs so they can be read on GitHub without running. Use the `Python (b2txt25)` kernel.
- **Randomness.** Seed anything stochastic (noise simulation, degradation) and record the seed in the
  output config.

## Upstream code

`nejm-brain-to-text` is a submodule pinned to a specific upstream commit. We **wrap** it (`b2t/rnn.py`,
`b2t/ngram.py`) rather than editing it, so it stays identical for everyone. If a change to upstream
code is ever unavoidable: fork it to the team's GitHub, point `.gitmodules` at the fork, and commit
there. To move to a newer upstream commit: `cd nejm-brain-to-text && git pull origin main && cd .. &&
git add nejm-brain-to-text`, in its own PR.
