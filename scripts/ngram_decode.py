"""Stage 2: WFST n-gram beam search (+ optional OPT-6.7B rescoring) over cached logits.

    python scripts/ngram_decode.py --logits outputs/logits/val.npz --lm 1gram --opt fp16 --gpu-mem 10GiB
    -> outputs/decodes/val__1gram_opt.jsonl   (one JSON record per trial with the scored N-best list)

Resumable: re-running with the same --out skips trials already written.
Env: b2txt25_lm (Linux/WSL only).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t import paths  # noqa: E402
from b2t.logits_io import LogitsFile  # noqa: E402
from b2t.ngram import NgramDecoder, load_llm  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logits", type=Path, required=True)
    ap.add_argument("--lm", default="1gram",
                    help="1gram | 3gram | 5gram | name of a folder in data/ngram_lms/ | path to an LM folder")
    ap.add_argument("--opt", default="none", choices=["none", "fp16", "int8"], help="OPT-6.7B rescoring")
    ap.add_argument("--gpu-mem", default=None, help='cap OPT GPU memory and offload the rest to CPU, e.g. "10GiB"')
    ap.add_argument("--rescore", action="store_true", help="rescore lattice with unpruned G (5gram only)")
    ap.add_argument("--acoustic-scale", type=float, default=0.325)
    ap.add_argument("--blank-penalty", type=float, default=90.0)
    ap.add_argument("--alpha", type=float, default=0.55)
    ap.add_argument("--nbest", type=int, default=100)
    ap.add_argument("--limit", type=int, help="only the first N trials (smoke test)")
    ap.add_argument("--out", type=Path, help="default: outputs/decodes/<logits stem>__<lm>[_opt].jsonl")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    lm_path = paths.ngram_lm(args.lm)
    if not (lm_path / "TLG.fst").exists():
        sys.exit(f"No TLG.fst in {lm_path}")
    tag = lm_path.name if args.lm not in paths.NGRAM_LMS else args.lm
    tag +=("" if args.opt == "none" else f"_opt{'' if args.opt == 'fp16' else '-int8'}")
    out = args.out or paths.DECODES_DIR / f"{args.logits.stem}__{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    lf = LogitsFile(args.logits)
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["key"] for line in f if line.strip()}
        print(f"Resuming: {len(done)} trials already in {out}")

    llm = None
    if args.opt != "none":
        t0 = time.time()
        llm = load_llm(precision=args.opt, gpu_mem=args.gpu_mem)
        print(f"Loaded OPT-6.7B ({args.opt}) in {time.time() - t0:.0f}s")
    dec = NgramDecoder(lm_path, acoustic_scale=args.acoustic_scale, blank_penalty=args.blank_penalty,
                       alpha=args.alpha, nbest=args.nbest, rescore=args.rescore, llm=llm)
    config = dict(dec.config(), lm=str(args.lm), opt=args.opt, logits=str(args.logits))
    out.with_suffix(".config.json").write_text(json.dumps(config, indent=2))

    from tqdm import tqdm
    n = min(len(lf), args.limit or len(lf))
    with open(out, "a") as f:
        for i in tqdm(range(n), desc=f"Decoding ({tag})", unit="trial"):
            key = str(lf.meta["key"][i])
            if key in done:
                continue
            res = dec.decode(lf[i])
            rec = {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in lf.meta.items()
                   if k != "phonemes"}
            rec.update(best=res["best"], nbest=res["nbest"])
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
