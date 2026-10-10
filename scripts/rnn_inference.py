"""Stage 1: run the frozen pretrained RNN on a data split and cache the logits.

    python scripts/rnn_inference.py --split val
    -> outputs/logits/val.npz  (+ prints greedy, no-LM phoneme error rate)

Env: b2txt25 (any OS, GPU recommended).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t import data, metrics, paths  # noqa: E402
from b2t.logits_io import save_logits  # noqa: E402
from b2t.phonemes import greedy_ctc_decode  # noqa: E402
from b2t.rnn import PretrainedRNN  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=data.SPLITS)
    ap.add_argument("--out", type=Path, help="default: outputs/logits/<split>.npz")
    ap.add_argument("--device", default=None, help="e.g. cuda, cuda:1, cpu (default: cuda if available)")
    ap.add_argument("--limit", type=int, help="only the first N trials (smoke test)")
    args = ap.parse_args()
    out = args.out or paths.LOGITS_DIR / f"{args.split}.npz"

    t0 = time.time()
    trials = data.load_split(args.split)[: args.limit]
    print(f"Loaded {len(trials)} {args.split} trials from {paths.HDF5_DIR} ({time.time() - t0:.0f}s)")

    rnn = PretrainedRNN(device=args.device)
    print(f"Model on {rnn.device}")
    logits = rnn.run(trials)
    save_logits(out, trials, logits)
    print(f"Saved logits -> {out}")

    if trials[0].phoneme_ids is not None:
        per = metrics.aggregate([metrics.seq_edits(t.phoneme_ids.tolist(), greedy_ctc_decode(l))
                                 for t, l in zip(trials, logits)])
        print(f"Greedy (no LM) phoneme error rate: {100 * per:.2f}%")


if __name__ == "__main__":
    main()
