"""Experiment 3: simulated posteriors built from ground-truth phonemes, without the RNN.

The simulator copies the RNN's error statistics, measured by aligning its greedy (no-LM) output with the
labels: the substitution matrix for variant (b) and the insertion/deletion rates for variant (c).
"""
from __future__ import annotations

from itertools import groupby
from typing import Callable, Optional, Sequence

import numpy as np

from .logits_io import LogitsFile
from .phonemes import BLANK, N_CLASSES, SIL, greedy_ctc_decode

MATCH, SUB, DEL, INS = "=", "S", "D", "I"


def align(ref: Sequence[int], hyp: Sequence[int]) -> list[tuple[str, Optional[int], Optional[int]]]:
    """Minimum-edit alignment as (op, ref symbol, hyp symbol) steps, None on the missing side.

    Ties prefer a match/substitution over a deletion over an insertion, so the alignment is deterministic.
    """
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    steps, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            steps.append((MATCH if ref[i - 1] == hyp[j - 1] else SUB, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            steps.append((DEL, ref[i - 1], None))
            i -= 1
        else:
            steps.append((INS, None, hyp[j - 1]))
            j -= 1
    return steps[::-1]


def error_stats(lf: LogitsFile) -> dict:
    """The RNN's greedy-vs-label errors over all trials in `lf`.

    `confusion[a, b]`: times label a came out as b (diagonal = correct). `deleted[a]`: times label a was
    dropped. `inserted[b]`: times b was output with no matching label. Rates are per label phoneme.
    """
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    deleted = np.zeros(N_CLASSES, dtype=np.int64)
    inserted = np.zeros(N_CLASSES, dtype=np.int64)
    for i in range(len(lf)):
        for op, r, h in align(lf.phoneme_ids(i), greedy_ctc_decode(lf[i])):
            if op in (MATCH, SUB):
                confusion[r, h] += 1
            elif op == DEL:
                deleted[r] += 1
            else:
                inserted[h] += 1
    n_ref = int(confusion.sum() + deleted.sum())
    n_sub = int(confusion.sum() - np.trace(confusion))
    n_del, n_ins = int(deleted.sum()), int(inserted.sum())
    return dict(confusion=confusion, deleted=deleted, inserted=inserted, n_ref=n_ref,
                sub_rate=n_sub / n_ref, del_rate=n_del / n_ref, ins_rate=n_ins / n_ref,
                per=(n_sub + n_del + n_ins) / n_ref)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    return z - np.logaddexp.reduce(z, axis=-1, keepdims=True)


MAX_DIST = 8  # runner-up strength is profiled by distance to the neighbor, 1..MAX_DIST frames (capped)


def _neighbors(symbols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each frame, the nearest frame with a different symbol: (distance in frames, its symbol).

    Ties go to the following frame. Distance is 0 where no other symbol exists (a single-symbol trial).
    """
    T = len(symbols)
    dist, sym = np.zeros(T, dtype=np.int64), np.zeros(T, dtype=np.int64)
    runs = [(int(k), len(list(g))) for k, g in groupby(symbols)]
    start = 0
    for j, (k, n) in enumerate(runs):
        left = runs[j - 1][0] if j else None
        right = runs[j + 1][0] if j + 1 < len(runs) else None
        for t in range(start, start + n):
            dl, dr = t - start + 1, start + n - t
            if right is not None and (left is None or dr <= dl):
                dist[t], sym[t] = dr, right
            elif left is not None:
                dist[t], sym[t] = dl, left
        start += n
    return dist, sym


def frame_stats(lf: LogitsFile, max_samples: int = 200_000, seed: int = 0) -> dict:
    """Empirical shape of the real RNN output, as samples the renderer draws from.

    Scores are log-probabilities relative to the frame's top class (so <= 0). "Peak" frames are non-blank
    argmax frames. The runner-up (2nd-best) score is profiled by distance to the nearest frame with a different
    argmax (the "neighbor"), since in real output the runner-up is usually that neighbor, fading with distance.
    Timing comes from runs of the argmax: frames per phoneme, per word boundary '|', and blank gaps before the
    first word, between words and after the last word.
    """
    peak_second = [[] for _ in range(MAX_DIST + 1)]
    blank_second = [[] for _ in range(MAX_DIST + 1)]
    peak_third, peak_blank, peak_rest, blank_rest = [], [], [], []
    peak_hits = blank_hits = n_peak = n_blank = 0
    phone_run, sil_run, lead_gap, word_gap, tail_gap = [], [], [], [], []
    for i in range(len(lf)):
        lp = _log_softmax(lf[i].astype(np.float64))
        am = lp.argmax(axis=-1)
        rel = lp - lp.max(axis=-1, keepdims=True)
        order = np.argsort(rel, axis=-1)
        srt = np.take_along_axis(rel, order, axis=-1)
        dist, nb = _neighbors(am)
        for t in np.flatnonzero(dist > 0):
            d = min(dist[t], MAX_DIST)
            if am[t] != BLANK:
                peak_second[d].append(srt[t, -2])
                peak_hits += order[t, -2] == nb[t]
                n_peak += 1
            else:
                blank_second[d].append(srt[t, -2])
                blank_hits += order[t, -2] == nb[t]
                n_blank += 1
        peak = am != BLANK
        peak_third.append(srt[peak, -3])
        peak_blank.append(rel[peak, BLANK])
        peak_rest.append(np.median(srt[peak, :-3], axis=-1))
        blank_rest.append(np.median(srt[~peak, :-2], axis=-1))
        runs = [(k, len(list(g))) for k, g in groupby(am)]
        for j, (k, n) in enumerate(runs):
            if k == SIL:
                sil_run.append(n)
            elif k != BLANK:
                phone_run.append(n)
            elif j == 0:
                lead_gap.append(n)
            elif j == len(runs) - 1:
                tail_gap.append(n)
            elif runs[j - 1][0] == SIL:
                word_gap.append(n)
    rng = np.random.default_rng(seed)

    def sample(parts):
        x = np.concatenate(parts) if isinstance(parts[0], np.ndarray) else np.array(parts, dtype=np.float64)
        return x if len(x) <= max_samples else rng.choice(x, max_samples, replace=False)

    return dict(peak_second=[sample(x) if x else None for x in peak_second],
                blank_second=[sample(x) if x else None for x in blank_second],
                peak_third=sample(peak_third), peak_blank=sample(peak_blank),
                peak_rest=sample(peak_rest), blank_rest=sample(blank_rest),
                peak_second_is_neighbor=peak_hits / n_peak, blank_second_is_neighbor=blank_hits / n_blank,
                phone_run=np.array(phone_run), sil_run=np.array(sil_run), lead_gap=np.array(lead_gap),
                word_gap=np.array(word_gap), tail_gap=np.array(tail_gap))


def uniform_partner(symbol: int, rng: np.random.Generator) -> int:
    """Third-best class on a peak frame: any other non-blank class, equally likely."""
    k = int(rng.integers(1, N_CLASSES - 1))
    return k if k < symbol else k + 1


def render(tokens: Sequence[int], n_frames: int, stats: dict, rng: np.random.Generator,
           partner: Callable[[int, np.random.Generator], int] = uniform_partner) -> np.ndarray:
    """Phoneme ids (with '|' after each word) -> (T, 41) log-probabilities shaped like the RNN's output.

    Each word is a blank gap, then its phonemes back to back, then '|'. Run lengths and gap proportions are
    drawn from `stats` (see `frame_stats`), and the gaps are sized so that T == n_frames when the tokens fit.
    Every peak is confident whether or not the token is correct. As in the real output, each frame's runner-up
    is its nearest neighbor in time, with a strength drawn for that distance; a peak's third-best class is
    `partner(token)`. T exceeds n_frames only if the tokens cannot fit at one frame each.
    """
    tokens = [int(t) for t in tokens]
    runs = [int(rng.choice(stats["sil_run"] if t == SIL else stats["phone_run"])) for t in tokens]
    # gap before each word; a token that repeats the previous one inside a word needs one blank to stay separate
    starts = [j for j, t in enumerate(tokens) if j == 0 or tokens[j - 1] == SIL]
    forced = sum(1 for j in range(1, len(tokens)) if j not in starts and tokens[j] == tokens[j - 1])
    min_gaps = max(len(starts) - 1, 0)  # at least one blank between words
    while sum(runs) + forced + min_gaps > n_frames and max(runs, default=1) > 1:
        runs[int(np.argmax(runs))] -= 1
    budget = max(n_frames - sum(runs) - forced - min_gaps, 0)
    weights = [stats["lead_gap"].mean()] + [stats["word_gap"].mean()] * min_gaps + [stats["tail_gap"].mean()]
    extra = rng.multinomial(budget, np.array(weights) / sum(weights)) if tokens else [n_frames, 0]
    gaps = [extra[0]] + [1 + e for e in extra[1:-1]] + [extra[-1]]

    frames = []
    for j, (t, n) in enumerate(zip(tokens, runs)):
        if j in starts:
            frames += [BLANK] * gaps[starts.index(j)]
        elif t == tokens[j - 1]:
            frames.append(BLANK)
        frames += [t] * n
    frames += [BLANK] * gaps[-1]
    frames = np.array(frames, dtype=np.int64)

    def draw(profile, d):
        while profile[d] is None and d > 1:
            d -= 1
        return min(float(rng.choice(profile[d])), -1e-3)

    T = len(frames)
    is_peak = frames != BLANK
    lp = np.empty((T, N_CLASSES))
    lp[is_peak] = rng.choice(stats["peak_rest"], is_peak.sum())[:, None]
    lp[~is_peak] = rng.choice(stats["blank_rest"], (~is_peak).sum())[:, None]
    lp = np.minimum(lp + rng.normal(0.0, 1.0, lp.shape), -1e-3)
    dist, nb = _neighbors(frames)
    for f, s in enumerate(frames):
        lp[f, s] = 0.0
        d = min(dist[f], MAX_DIST)
        if s == BLANK:
            if d:
                lp[f, nb[f]] = draw(stats["blank_second"], d)
            continue
        third = min(float(rng.choice(stats["peak_third"])), -1e-3)
        second = max(draw(stats["peak_second"], d), third) if d else third
        if d:
            lp[f, nb[f]] = second
        if nb[f] != BLANK or not d:
            lp[f, BLANK] = min(float(rng.choice(stats["peak_blank"])), second)
        p = partner(s, rng)
        while p == nb[f]:
            p = partner(s, rng)
        lp[f, p] = min(third, second)
    return _log_softmax(lp)


PHONEMES = np.arange(1, SIL)  # the 39 phoneme classes (no blank, no word boundary)


def uniform_substitutions(rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Variant (a): every phoneme is swapped with probability `rate`, to any other phoneme equally likely.

    Returns (p_sub, M): p_sub[a] is the chance label a is swapped and row M[a] the distribution of what it
    becomes. Word boundaries are never swapped, in either variant (the RNN almost never confuses them).
    """
    p_sub = np.zeros(N_CLASSES)
    p_sub[PHONEMES] = rate
    M = np.zeros((N_CLASSES, N_CLASSES))
    M[np.ix_(PHONEMES, PHONEMES)] = 1.0
    M[PHONEMES, PHONEMES] = 0.0
    M[SIL, PHONEMES] = 1.0  # only used as the word boundary's third-best class
    return p_sub, M / M.sum(axis=1, keepdims=True).clip(min=1)


def confusion_substitutions(stats: dict, smoothing: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Variant (b): each phoneme is swapped at the RNN's own rate for it, into what the RNN confuses it with.

    `stats` is `error_stats` output. p_sub[a] is the RNN's substitution rate for label a (swaps into other
    phonemes over all occurrences of a); row M[a] is its swap counts plus `smoothing` per pair, so pairs never
    seen remain possible but rare. Calibration then scales p_sub to reach the target PER.
    """
    C = stats["confusion"].astype(np.float64)
    swaps = C[np.ix_(PHONEMES, PHONEMES)].copy()
    np.fill_diagonal(swaps, 0.0)
    p_sub = np.zeros(N_CLASSES)
    p_sub[PHONEMES] = swaps.sum(axis=1) / (C[PHONEMES].sum(axis=1) + stats["deleted"][PHONEMES]).clip(min=1)
    rows = swaps + smoothing
    np.fill_diagonal(rows, 0.0)
    M = np.zeros((N_CLASSES, N_CLASSES))
    M[np.ix_(PHONEMES, PHONEMES)] = rows / rows.sum(axis=1, keepdims=True)
    M[SIL, PHONEMES] = 1.0 / len(PHONEMES)
    return p_sub, M


def corrupt(tokens: Sequence[int], p_sub: np.ndarray, M: np.ndarray, rng: np.random.Generator) -> list[int]:
    """Swap each token t with probability p_sub[t] for a class drawn from M[t].

    Draws two uniforms per token whether or not it is swapped, so with the same seed a larger p_sub only adds
    swaps (needed for calibration to be monotonic).
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    u, v = rng.random(len(tokens)), rng.random(len(tokens))
    out = tokens.copy()
    for j in np.flatnonzero(u < p_sub[tokens]):
        out[j] = min(int(np.searchsorted(np.cumsum(M[tokens[j]]), v[j], side="right")), N_CLASSES - 1)
    return out.tolist()


def calibrate(truths: Sequence[Sequence[int]], p_sub: np.ndarray, M: np.ndarray, target: float,
              seed: int = 0, iters: int = 30) -> tuple[float, float]:
    """Scale p_sub so the corrupted sequences have phoneme error rate `target`. Returns (scale, achieved PER).

    Bisection with the same seed at every step. The renderer adds no errors of its own, so this is also the
    greedy PER of the rendered posteriors.
    """
    from .metrics import aggregate, seq_edits

    def per(scale):
        rng = np.random.default_rng(seed)
        p = np.minimum(p_sub * scale, 1.0)
        return aggregate([seq_edits(t, corrupt(t, p, M, rng)) for t in truths])

    lo, hi = 0.0, 1.0
    while per(hi) < target and hi < 1e3:
        hi *= 2
    for _ in range(iters):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if per(mid) < target else (lo, mid)
    return hi, per(hi)


def matrix_partner(M: np.ndarray) -> Callable[[int, np.random.Generator], int]:
    """Third-best class for a peak frame of symbol s, drawn from row M[s] (same swaps the variant makes)."""
    cdf = np.cumsum(M, axis=1)

    def partner(symbol: int, rng: np.random.Generator) -> int:
        k = int(np.searchsorted(cdf[symbol], rng.random(), side="right"))
        return min(k, N_CLASSES - 1) if cdf[symbol, -1] > 0 else uniform_partner(symbol, rng)
    return partner
