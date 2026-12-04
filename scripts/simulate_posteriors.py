"""Experiment 3: simulated posteriors built from ground-truth phonemes, without the RNN.

    python scripts/simulate_posteriors.py --variant a            # -> outputs/logits/val_sim_a.npz (+ .config.json)
    python scripts/simulate_posteriors.py --variant b --seed 1   # -> outputs/logits/val_sim_b_seed1.npz
    python scripts/simulate_posteriors.py --variant real-logprob # real logits as log-probabilities (decoder check)
    python scripts/simulate_posteriors.py --variant b --recoverable --cluster   # -> val_sim_b_rc.npz
    python scripts/simulate_posteriors.py --variant c --recoverable --cluster   # -> val_sim_c_rc.npz

Variants (b2t/simulate.py): a = uniform phoneme swaps, b = swaps copying the RNN's confusions, c = b plus
deletions and insertions at the RNN's rates; all calibrated so their greedy PER equals the real RNN's on the same split, and rendered with the real output's timing and
scores. Two optional fixes (file suffix _r, _c or _rc): --recoverable keeps the true phoneme close behind a
wrong winner, at the strength the real RNN gives it (in c also: dropped phonemes keep a real score nearby,
inserted ones are short and weak); --cluster gives each trial a difficulty weight (corpus
level x Gamma noise, fitted so the share of error-free trials matches real). `real-logprob` is the RNN's own output passed through log-softmax: decoding it should give exactly the
same results as the raw logits, which confirms that the decoder normalizes its input. The output has the same
format and metadata as the source logits (plus `sim_phonemes`, the corrupted sequence), so decode it with
scripts/ngram_decode.py --logits <file> and score it with scripts/evaluate.py as usual.
Env: either.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t import metrics, paths  # noqa: E402
from b2t.logits_io import LogitsFile  # noqa: E402
from b2t.phonemes import greedy_ctc_decode  # noqa: E402
from b2t.simulate import (DEL, INS, MATCH, SUB, align, calibrate, confusion_substitutions, corrupt,  # noqa: E402
                          error_stats, fit_clustering, frame_stats, indel_rates, matrix_partner, render,
                          scale_indel, trial_weights, uniform_substitutions)


def save_like(path: Path, lf: LogitsFile, logits: list[np.ndarray], **extra_meta) -> None:
    """Write `logits` with all of `lf`'s per-trial metadata, in the `save_logits` layout."""
    lengths = np.array([len(x) for x in logits], dtype=np.int64)
    np.savez_compressed(path, logits=np.concatenate(logits, axis=0).astype(np.float32),
                        offsets=np.concatenate([[0], np.cumsum(lengths)]), **lf.meta,
                        **{k: np.asarray(v) for k, v in extra_meta.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=["a", "b", "c", "real-logprob"])
    ap.add_argument("--logits", type=Path, default=paths.LOGITS_DIR / "val.npz",
                    help="real RNN logits: source of the labels, trial lengths and all statistics")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoothing", type=float, default=0.1, help="variant b: pseudo-count per swap pair")
    ap.add_argument("--recoverable", action="store_true", help="swapped tokens keep the truth close behind")
    ap.add_argument("--cluster", action="store_true", help="per-trial difficulty, so errors cluster in hard trials")
    ap.add_argument("--out", type=Path, help="default: outputs/logits/<logits stem>_sim_<variant>[_seed<N>].npz")
    args = ap.parse_args()

    lf = LogitsFile(args.logits)
    fixes = ("r" if args.recoverable else "") + ("c" if args.cluster else "")
    tag = args.variant.replace("-", "_") + (f"_{fixes}" if fixes else "") + (f"_seed{args.seed}" if args.seed else "")
    out = args.out or paths.LOGITS_DIR / f"{args.logits.stem}_sim_{tag}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.variant == "real-logprob":
        logits = [lf[i] - np.logaddexp.reduce(lf[i], axis=-1, keepdims=True) for i in range(len(lf))]
        save_like(out, lf, logits)
        out.with_suffix(".config.json").write_text(json.dumps(dict(variant=args.variant, logits=str(args.logits)),
                                                              indent=2))
        print(f"Wrote {out}")
        return

    truths = [lf.phoneme_ids(i) for i in range(len(lf))]
    es, fs = error_stats(lf), frame_stats(lf, seed=args.seed)
    p_sub, M = uniform_substitutions(1.0) if args.variant == "a" else confusion_substitutions(es, args.smoothing)
    indel = indel_rates(es, args.smoothing) if args.variant == "c" else None
    shape, tried = None, None
    if args.cluster:
        shape, scale, per, tried = fit_clustering(truths, p_sub, M, es, seed=args.seed, indel=indel)
        weights = trial_weights(es, shape, args.seed)
    else:
        weights = np.ones(len(truths))
        scale, per = calibrate(truths, p_sub, M, es["per"], seed=args.seed, indel=indel)
    rng = np.random.default_rng(args.seed)  # same stream as calibration, so the PER matches
    p, ind = np.minimum(p_sub * scale, 1.0), scale_indel(indel, scale)
    detail = [corrupt(t, p, M, rng, w, ind, detail=True) for t, w in zip(truths, weights)]
    corrupted = [c for c, _, _, _ in detail]

    rng = np.random.default_rng([args.seed, 1])
    partner = matrix_partner(M)
    ts = es["truth_score"] if args.recoverable else None
    ids = es if args.recoverable and indel is not None else None
    logits = [render(c, len(lf[i]), fs, rng, partner=partner, truth=tr if ts is not None else None,
                     truth_score=ts, inserted=ins, deleted=dels, indel_stats=ids)
              for i, (c, tr, ins, dels) in enumerate(detail)]
    greedy_per = metrics.aggregate([metrics.seq_edits(t, greedy_ctc_decode(x)) for t, x in zip(truths, logits)])
    assert all(greedy_ctc_decode(x) == c for x, c in zip(logits, corrupted)), "renderer changed a sequence"

    save_like(out, lf, logits, sim_phonemes=[" ".join(map(str, c)) for c in corrupted])
    zero = float(np.mean([c == list(t) for c, t in zip(corrupted, truths)]))
    ops = [op for t, c in zip(truths, corrupted) for op, _, _ in align(t, c) if op != MATCH]
    n_ref = sum(len(t) for t in truths)
    split = {k: ops.count(op) / n_ref for k, op in (("sub", SUB), ("del", DEL), ("ins", INS))}
    config = dict(variant=args.variant, logits=str(args.logits), seed=args.seed, smoothing=args.smoothing,
                  recoverable=args.recoverable, cluster=args.cluster, gamma_shape=shape, cluster_fit=tried,
                  error_free_trials=zero, real_error_free_trials=float(np.mean(es["trial_edits"][:, 0] == 0)),
                  target_per=es["per"], target_split={"sub": es["sub_rate"], "del": es["del_rate"], "ins": es["ins_rate"]},
                  split=split, scale=scale, corrupted_per=per, greedy_per=greedy_per,
                  length_changed=sum(len(x) != len(lf[i]) for i, x in enumerate(logits)), n_trials=len(lf))
    out.with_suffix(".config.json").write_text(json.dumps(config, indent=2))
    print(f"Variant {tag}: scale {scale:.4f}, greedy PER {100 * greedy_per:.3f}% "
          f"(real {100 * es['per']:.3f}%)\nWrote {out}")


if __name__ == "__main__":
    main()
