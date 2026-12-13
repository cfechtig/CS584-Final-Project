"""WFST n-gram beam search + optional OPT rescoring, run in-process (no redis).

Reproduces the per-trial path of upstream `language-model-standalone.py` (reset -> DecodeNumpy ->
FinishDecoding -> [Rescore] -> augment_nbest -> [OPT rescore]) but returns the full scored N-best
list instead of only the top sentence, so later experiments can rescore/correct it.

Requires the `b2txt25_lm` environment (Linux/WSL only; `lm_decoder` is a compiled Kaldi extension).
"""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
from typing import Optional

import numpy as np

from . import paths
from .phonemes import rearrange_for_lm

logger = logging.getLogger(__name__)


def _load_upstream_lm_module():
    path = paths.UPSTREAM_DIR / "language_model" / "language-model-standalone.py"
    spec = importlib.util.spec_from_file_location("lm_standalone", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_llm(model_name: str = "facebook/opt-6.7b", precision: str = "fp16",
             gpu_mem: Optional[str] = None, cache_dir: Optional[str] = None):
    """Load a causal language model for rescoring.

    precision="fp16" matches upstream. It needs ~13.4 GB, so on GPUs with less VRAM pass `gpu_mem`
    (e.g. "10GiB") to offload the remaining layers to CPU: identical scores, slower.
    precision="int8" fits in ~7 GB but slightly changes LLM scores.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    tok.padding_side = "right"
    tok.pad_token = tok.eos_token
    kwargs = dict(cache_dir=cache_dir, low_cpu_mem_usage=True)
    if precision == "fp16":
        kwargs["torch_dtype"] = torch.float16
        kwargs["device_map"] = "auto" if gpu_mem else {"": 0}
        if gpu_mem:
            kwargs["max_memory"] = {0: gpu_mem, "cpu": "64GiB"}
    elif precision == "int8":
        kwargs["load_in_8bit"] = True
        kwargs["device_map"] = {"": 0}
    else:
        raise ValueError(precision)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).eval()
    return model, tok


def _clean_hypothesis(hyp: str) -> str:
    # same cleanup upstream applies before LLM scoring
    hyp = hyp.strip().replace(">", "").replace("  ", " ")
    for p in (",", ".", "?"):
        hyp = hyp.replace(" " + p, p)
    return hyp


def rescore_hypotheses(llm, hyps: list[str], length_penalty: float = 0.0) -> list[float]:
    """Score candidate sentences with a loaded causal language model."""
    model, tok = llm
    device = next(model.parameters()).device
    try:
        return list(_load_upstream_lm_module().rescore_with_llm(
            model, tok, device, hyps, length_penalty))
    except RuntimeError as e:  # OOM: score in chunks, as upstream does
        logger.warning("LLM rescoring in chunks after error: %s", e)
        import torch
        torch.cuda.empty_cache()
        out, step = [], max(1, int(np.ceil(len(hyps) / 5)))
        up = _load_upstream_lm_module()
        for i in range(0, len(hyps), step):
            out.extend(up.rescore_with_llm(
                model, tok, device, hyps[i:i + step], length_penalty))
        return out


class NgramDecoder:
    # defaults = the published baseline command in upstream model_training/README.md
    def __init__(
        self,
        lm_path: Path,
        acoustic_scale: float = 0.325,
        blank_penalty: float = 90.0,
        alpha: float = 0.55,
        nbest: int = 100,
        rescore: bool = False,
        llm=None,  # (model, tokenizer) from load_llm, or None for n-gram only
        length_penalty: float = 0.0,
        top_candidates_to_augment: int = 20,
        score_penalty_percent: float = 0.01,
    ):
        self.up = _load_upstream_lm_module()
        self.acoustic_scale = acoustic_scale
        self.blank_penalty = blank_penalty
        self.alpha = alpha
        self.nbest = nbest
        self.rescore = rescore
        self.llm = llm
        self.length_penalty = length_penalty
        self.top_candidates_to_augment = top_candidates_to_augment
        self.score_penalty_percent = score_penalty_percent
        self.decoder = self.up.build_lm_decoder(
            str(lm_path), max_active=7000, min_active=200, beam=17.0, lattice_beam=8.0,
            acoustic_scale=acoustic_scale, ctc_blank_skip_threshold=1.0, length_penalty=0.0, nbest=nbest,
        )

    def config(self) -> dict:
        return dict(acoustic_scale=self.acoustic_scale, blank_penalty=self.blank_penalty, alpha=self.alpha,
                    nbest=self.nbest, rescore=self.rescore, llm=self.llm is not None,
                    length_penalty=self.length_penalty, top_candidates_to_augment=self.top_candidates_to_augment,
                    score_penalty_percent=self.score_penalty_percent)

    def decode(self, logits: np.ndarray) -> dict:
        """logits: (T, 41) in RNN class order. Returns {"best": str, "nbest": [{sentence, ac, ngram, llm, total}]}."""
        up = self.up
        x = np.ascontiguousarray(rearrange_for_lm(logits.astype(np.float32)))
        self.decoder.Reset()
        up.lm_decoder.DecodeNumpy(self.decoder, x, np.zeros_like(x), np.log(self.blank_penalty))
        self.decoder.FinishDecoding()
        if self.rescore:
            self.decoder.Rescore()

        cands = [[d.sentence, d.ac_score, d.lm_score] for d in self.decoder.result()]
        if not cands:
            return {"best": "", "nbest": []}
        if self.nbest > 1:
            cands = up.augment_nbest(
                nbest=cands, top_candidates_to_augment=self.top_candidates_to_augment,
                acoustic_scale=self.acoustic_scale, score_penalty_percent=self.score_penalty_percent,
            )

        if self.llm is None:
            nbest = [dict(sentence=s.strip(), ac=float(a), ngram=float(l), llm=0.0,
                          total=float(self.acoustic_scale * a + l)) for s, a, l in cands]
            best = self.decoder.result()[0].sentence  # upstream returns the raw WFST top-1 here
        else:
            cands = [(_clean_hypothesis(s), a, l) for s, a, l in cands]
            cands = [c for c in cands if c[0]]
            llm_scores = self._llm_scores([c[0] for c in cands])
            nbest = []
            for (s, a, l), m in zip(cands, llm_scores):
                total = self.acoustic_scale * a + (1 - self.alpha) * l + self.alpha * m
                nbest.append(dict(sentence=s, ac=float(a), ngram=float(l), llm=float(m), total=float(total)))
            best = max(nbest, key=lambda d: d["total"])["sentence"] if nbest else ""

        nbest.sort(key=lambda d: d["total"], reverse=True)
        return {"best": best, "nbest": nbest}

    def _llm_scores(self, hyps: list[str]) -> list[float]:
        return rescore_hypotheses(self.llm, hyps, self.length_penalty)
