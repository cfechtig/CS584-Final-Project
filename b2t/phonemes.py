"""Phoneme vocabulary of the pretrained RNN (matches upstream LOGIT_TO_PHONEME)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

BLANK = 0
SIL = 40  # word boundary token ("|"), last class of the RNN output

LOGIT_TO_PHONEME = [
    "BLANK",
    "AA", "AE", "AH", "AO", "AW",
    "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G",
    "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW",
    "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V",
    "W", "Y", "Z", "ZH",
    "|",
]
N_CLASSES = len(LOGIT_TO_PHONEME)


def greedy_ctc_decode(logits: np.ndarray) -> list[int]:
    """Best-path CTC decoding: argmax per frame, merge repeats, drop blanks."""
    best = np.argmax(logits, axis=-1)
    out = []
    prev = None
    for p in best:
        p = int(p)
        if p != prev and p != BLANK:
            out.append(p)
        prev = p
    return out


def ids_to_phonemes(ids: Sequence[int]) -> list[str]:
    return [LOGIT_TO_PHONEME[i] for i in ids]


def rearrange_for_lm(logits: np.ndarray) -> np.ndarray:
    """Reorder classes from [BLANK, phonemes..., SIL] to [BLANK, SIL, phonemes...] as the WFST expects."""
    return np.concatenate((logits[..., 0:1], logits[..., -1:], logits[..., 1:-1]), axis=-1)
