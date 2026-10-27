"""Canonical locations of data, models and outputs.

Every path can be overridden with an environment variable, so teammates with
data in a different place don't have to edit code. Put overrides in a
`.env`-style shell profile, not in this file.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_DIR = REPO_ROOT / "nejm-brain-to-text"


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser() if value else default


# Dryad data, extracted into the submodule's (git-ignored) data/ folder.
DATA_DIR = _env_path("B2T_DATA_DIR", UPSTREAM_DIR / "data")
HDF5_DIR = _env_path("B2T_HDF5_DIR", DATA_DIR / "t15_copyTask_neuralData" / "hdf5_data_final")
RNN_MODEL_DIR = _env_path("B2T_RNN_MODEL_DIR", DATA_DIR / "t15_pretrained_rnn_baseline")
DESCRIPTION_CSV = DATA_DIR / "t15_copyTaskData_description.csv"

# Pretrained n-gram LMs (1-gram ships with the repo; 3/5-gram come from a separate Dryad release).
LM_DIR = _env_path("B2T_LM_DIR", UPSTREAM_DIR / "language_model" / "pretrained_language_models")
NGRAM_LMS = {
    "1gram": LM_DIR / "openwebtext_1gram_lm_sil",
    "3gram": LM_DIR / "openwebtext_3gram_lm_sil",
    "5gram": LM_DIR / "openwebtext_5gram_lm_sil",
}
# n-gram LMs we build ourselves (scripts/build_ngram.sh) or download prebuilt; one folder per LM.
NGRAM_DIR = _env_path("B2T_NGRAM_DIR", DATA_DIR / "ngram_lms")
# Hugging Face dataset repo with prebuilt LMs, val logits and N-best decodes (scripts/hf_baseline.py).
HF_REPO = os.environ.get("B2T_HF_REPO", "chafec/cs584-b2t-baseline")


def ngram_lm(name: str) -> Path:
    """Resolve an LM name ("1gram", a folder in NGRAM_DIR, or a path) to its folder."""
    if name in NGRAM_LMS:
        return NGRAM_LMS[name]
    if (NGRAM_DIR / name).is_dir():
        return NGRAM_DIR / name
    return Path(name)

# Large generated artifacts (logits, n-best lists). Git-ignored.
OUTPUT_DIR = _env_path("B2T_OUTPUT_DIR", REPO_ROOT / "outputs")
LOGITS_DIR = OUTPUT_DIR / "logits"
DECODES_DIR = OUTPUT_DIR / "decodes"

# Small, reviewable result summaries (metrics JSON/CSV). Committed.
RESULTS_DIR = REPO_ROOT / "results"
