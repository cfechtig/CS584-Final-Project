"""Loading T15 copy-task trials from the Dryad HDF5 files."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import paths

SPLITS = ("train", "val", "test")


@dataclass
class Trial:
    session: str               # e.g. "t15.2023.08.13"
    block: int
    trial: int
    corpus: str                # from the description CSV (e.g. "Switchboard", "Random")
    features: np.ndarray       # (T, 512) float32, 20 ms bins
    sentence: Optional[str]    # ground truth text (None on test split)
    phoneme_ids: Optional[np.ndarray] = field(default=None, repr=False)  # ground truth, no blanks

    @property
    def key(self) -> str:
        """Stable identifier used to join results across experiments."""
        return f"{self.session}/b{self.block:02d}/t{self.trial:03d}"


def list_sessions(hdf5_dir: Path = paths.HDF5_DIR) -> list[str]:
    return sorted(p.name for p in Path(hdf5_dir).iterdir() if p.is_dir())


def _corpus_lookup(csv_path: Path) -> dict[tuple[str, int], str]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    return {(row["Date"], int(row["Block number"])): row["Corpus"] for _, row in df.iterrows()}


def load_split(
    split: str = "val",
    sessions: Optional[list[str]] = None,
    hdf5_dir: Path = paths.HDF5_DIR,
    csv_path: Path = paths.DESCRIPTION_CSV,
) -> list[Trial]:
    """Load every trial of `split`, ordered by session then HDF5 key (same order as upstream)."""
    import h5py

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    corpus = _corpus_lookup(csv_path)
    trials = []
    for session in sessions or list_sessions(hdf5_dir):
        fp = Path(hdf5_dir) / session / f"data_{split}.hdf5"
        if not fp.exists():
            continue
        date = "-".join(session.split(".")[1:])
        with h5py.File(fp, "r") as f:
            for key in f.keys():
                g = f[key]
                block = int(g.attrs["block_num"])
                phonemes = None
                if "seq_class_ids" in g:
                    phonemes = g["seq_class_ids"][: int(g.attrs["seq_len"])].astype(np.int64)
                sentence = g.attrs["sentence_label"] if "sentence_label" in g.attrs else None
                trials.append(Trial(
                    session=session,
                    block=block,
                    trial=int(g.attrs["trial_num"]),
                    corpus=corpus.get((date, block), "unknown"),
                    features=g["input_features"][:].astype(np.float32),
                    sentence=sentence,
                    phoneme_ids=phonemes,
                ))
    return trials
