"""Error-rate metrics. All rates are aggregate (sum of edits / sum of reference lengths), as upstream."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Hashable, Sequence

import editdistance


def normalize_text(sentence: str) -> str:
    """Upstream `remove_punctuation`: lowercase, keep letters/apostrophes/hyphens, collapse spaces."""
    sentence = re.sub(r"[^a-zA-Z\- ']", "", sentence)
    sentence = sentence.replace("- ", " ").lower()
    sentence = sentence.replace("--", "").lower()
    sentence = sentence.replace(" '", "'").lower()
    return " ".join(sentence.split())


def word_edits(ref: str, hyp: str) -> tuple[int, int]:
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    return editdistance.eval(r, h), len(r)


def char_edits(ref: str, hyp: str) -> tuple[int, int]:
    r, h = normalize_text(ref), normalize_text(hyp)
    return editdistance.eval(r, h), len(r)


def seq_edits(ref: Sequence[Hashable], hyp: Sequence[Hashable]) -> tuple[int, int]:
    return editdistance.eval(list(ref), list(hyp)), len(ref)


def aggregate(edits: Sequence[tuple[int, int]]) -> float:
    e = sum(x[0] for x in edits)
    n = sum(x[1] for x in edits)
    return e / n if n else float("nan")


def error_rates(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float]:
    return {
        "wer": aggregate([word_edits(r, h) for r, h in zip(refs, hyps)]),
        "cer": aggregate([char_edits(r, h) for r, h in zip(refs, hyps)]),
        "n_trials": len(refs),
    }


def breakdown(groups: Sequence[str], refs: Sequence[str], hyps: Sequence[str]) -> dict[str, dict[str, float]]:
    """Error rates per group label (e.g. corpus or session)."""
    idx = defaultdict(list)
    for i, g in enumerate(groups):
        idx[str(g)].append(i)
    return {g: error_rates([refs[i] for i in ii], [hyps[i] for i in ii]) for g, ii in sorted(idx.items())}
