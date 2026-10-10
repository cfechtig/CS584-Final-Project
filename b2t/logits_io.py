"""Cached RNN outputs: one .npz per (split, condition), readable without torch or pickle.

Layout: `logits` is every trial's (T_i, 41) array concatenated on axis 0; `offsets[i]:offsets[i+1]`
slices trial i. Per-trial metadata columns are stored as plain arrays alongside.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .data import Trial

META_COLUMNS = ("key", "session", "block", "trial", "corpus", "sentence", "phonemes")


def save_logits(path: Path, trials: Sequence[Trial], logits: Sequence[np.ndarray], **extra_meta) -> None:
    assert len(trials) == len(logits)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(l) for l in logits], dtype=np.int64)
    np.savez_compressed(
        path,
        logits=np.concatenate(logits, axis=0).astype(np.float32),
        offsets=np.concatenate([[0], np.cumsum(lengths)]),
        key=np.array([t.key for t in trials]),
        session=np.array([t.session for t in trials]),
        block=np.array([t.block for t in trials]),
        trial=np.array([t.trial for t in trials]),
        corpus=np.array([t.corpus for t in trials]),
        sentence=np.array([t.sentence or "" for t in trials]),
        # ground-truth phoneme ids as space-separated strings ("" on test split)
        phonemes=np.array([" ".join(map(str, t.phoneme_ids)) if t.phoneme_ids is not None else "" for t in trials]),
        **{k: np.asarray(v) for k, v in extra_meta.items()},
    )


class LogitsFile:
    """Read-only view of a cached logits file. `lf[i]` -> (T_i, 41) logits; `lf.meta[col][i]` -> metadata."""

    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=False)
        self.path = Path(path)
        self._logits = z["logits"]
        self._offsets = z["offsets"]
        self.meta = {k: z[k] for k in z.files if k not in ("logits", "offsets")}

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return self._logits[self._offsets[i]: self._offsets[i + 1]]

    def phoneme_ids(self, i: int) -> Optional[list[int]]:
        s = str(self.meta["phonemes"][i])
        return [int(p) for p in s.split()] if s else None
