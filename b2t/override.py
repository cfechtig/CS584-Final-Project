"""LM-override metrics: how far a decoder's output moves from the RNN's own (no-LM) phoneme evidence.

Per trial: truth R (dataset labels), greedy G (RNN argmax, no LM), and the decoded sentence H converted
with `sentence_to_phoneme_ids`. Drift = edits(G, H) / len(G); "hurt" = H is farther from R than G was.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from . import metrics
from .logits_io import LogitsFile
from .phonemes import LOGIT_TO_PHONEME, SIL, greedy_ctc_decode

_g2p = None
_gpt2 = None


def _ensure_nltk_tagger() -> None:
    """NLTK >= 3.8.2 looks for `averaged_perceptron_tagger_eng`, which g2p_en does not download."""
    import nltk
    try:
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except LookupError:
        try:
            nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        except Exception:  # older NLTK: the resource doesn't exist and isn't needed
            pass


def sentence_to_phoneme_ids(sentence: str) -> list[int]:
    """Sentence -> RNN phoneme ids, '|' after every word (same recipe as the dataset's labels)."""
    global _g2p
    text = re.sub(r"[^a-zA-Z\- ']", "", sentence).replace("--", "").lower()
    if not text.strip():
        return []
    if _g2p is None:
        from g2p_en import G2p
        _g2p = G2p()  # downloads the NLTK data it knows about
        _ensure_nltk_tagger()
    ids = []
    for p in _g2p(text):
        if p == " ":
            ids.append(SIL)
            continue
        p = re.sub(r"[0-9]", "", p)
        if re.fullmatch(r"[A-Z]+", p):
            ids.append(LOGIT_TO_PHONEME.index(p))
    ids.append(SIL)
    return ids


def mean_entropy(logits: np.ndarray) -> float:
    """Mean per-frame entropy (nats) of the RNN posteriors; higher = less confident."""
    z = logits - logits.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return float(-(np.exp(logp) * logp).sum(axis=-1).mean())


def lm_effect(truth: list[int], greedy: list[int], hyp: list[int]) -> str:
    """'helped' if the decoded phonemes are closer to the truth than the RNN's greedy output, 'hurt' if farther."""
    d_greedy = metrics.seq_edits(truth, greedy)[0]
    d_hyp = metrics.seq_edits(truth, hyp)[0]
    return "helped" if d_hyp < d_greedy else "hurt" if d_hyp > d_greedy else "neutral"


def fluency_scores(sentences: list[str]) -> list[float]:
    """GPT-2 small mean log-probability per token of each (normalized) sentence; higher = more fluent."""
    global _gpt2
    import torch
    if _gpt2 is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _gpt2 = (AutoModelForCausalLM.from_pretrained("gpt2").eval(), AutoTokenizer.from_pretrained("gpt2"))
    model, tok = _gpt2
    scores = []
    with torch.no_grad():
        for s in sentences:
            ids = tok(tok.bos_token + metrics.normalize_text(s), return_tensors="pt").input_ids
            scores.append(-model(ids, labels=ids).loss.item() if ids.shape[1] > 1 else float("-inf"))
    return scores


def fluency_summary(gains: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean fluency gain (decoded minus truth, GPT-2 log-prob per token) with a bootstrap 95% CI."""
    boot = np.random.default_rng(seed).choice(gains, (n_boot, len(gains))).mean(axis=1)
    return {"mean_gain": float(gains.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "more_fluent_rate": float((gains > 0).mean()), "n_trials": len(gains)}


def trial_rows(records: list[dict], lf: LogitsFile) -> list[dict]:
    """Per-trial measurements for decode records, joined to their logits by trial key."""
    index = {str(k): i for i, k in enumerate(lf.meta["key"])}
    rows = []
    for r in records:
        i = index[r["key"]]
        truth, greedy = lf.phoneme_ids(i), greedy_ctc_decode(lf[i])
        # word-perfect decodes use the labels, so alternate pronunciations don't count as drift or harm
        hyp = truth if metrics.word_edits(r["sentence"], r["best"])[0] == 0 else sentence_to_phoneme_ids(r["best"])
        rows.append(dict(
            key=r["key"], corpus=r["corpus"], ref=r["sentence"], hyp=r["best"],
            word_edits=metrics.word_edits(r["sentence"], r["best"]),
            drift=metrics.seq_edits(greedy, hyp),
            effect=lm_effect(truth, greedy, hyp),
            entropy=mean_entropy(lf[i]),
            floor=metrics.seq_edits(truth, sentence_to_phoneme_ids(r["sentence"])),
        ))
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "wer": metrics.aggregate([r["word_edits"] for r in rows]),
        "drift": metrics.aggregate([r["drift"] for r in rows]),
        **{f"{e}_rate": sum(r["effect"] == e for r in rows) / n for e in ("helped", "hurt", "neutral")},
        "n_trials": n,
    }


def override_report(records: list[dict], lf: LogitsFile, fluency: bool = True) -> dict:
    """All override metrics for one decode: overall, by corpus, by RNN-confidence quartile (Q1 = most confident)."""
    rows = trial_rows(records, lf)
    edges = np.quantile([r["entropy"] for r in rows], [0.25, 0.5, 0.75])
    by_corpus, by_quartile = defaultdict(list), defaultdict(list)
    for r in rows:
        by_corpus[r["corpus"]].append(r)
        by_quartile[f"Q{int(np.searchsorted(edges, r['entropy'], side='right')) + 1}"].append(r)
    report = {
        "overall": summarize(rows),
        "by_corpus": {g: summarize(rs) for g, rs in sorted(by_corpus.items())},
        "by_entropy_quartile": {q: summarize(rs) for q, rs in sorted(by_quartile.items())},
        "entropy_quartile_edges": edges.tolist(),
        "conversion_floor_per": metrics.aggregate([r["floor"] for r in rows]),
    }
    if fluency:
        # trials with word errors (and a non-empty decode); "random" is the strict set where the LM can't help
        errs = [r for r in rows if r["word_edits"][0] > 0 and metrics.normalize_text(r["hyp"])]
        if errs:
            scores = fluency_scores([r["ref"] for r in errs] + [r["hyp"] for r in errs])
            gains = np.array(scores[len(errs):]) - np.array(scores[:len(errs)])
            is_random = np.array([r["corpus"] == "Random" for r in errs])
            report["fluency"] = {"all": fluency_summary(gains)}
            if is_random.any():
                report["fluency"]["random"] = fluency_summary(gains[is_random])
    return report
