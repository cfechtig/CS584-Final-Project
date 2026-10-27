"""LM step 1b: val-sentence occurrences to add back for an "as-is" (paper-like) LM.

    python scripts/lm_asis_hits.py --hits ~/.cache/b2t/lm_build/owt2/val_hits.txt --fraction 0.01 \
        --out ~/.cache/b2t/lm_build/owt2/asis_hits_1pct.txt

lm_corpus.py removes every val-sentence occurrence from the buckets and collects them, from the whole
corpus, in val_hits.txt. For an LM trained on a fraction f of the corpus, this writes back:
  - each occurrence with probability f (seeded), so common lines ("of course") keep their natural frequency;
  - at least one copy of every distinct val sentence found, because the paper's full-corpus LM contained
    the n-grams of every overlapping sentence.
as-is corpus = buckets + this file. Env: either.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hits", type=Path, required=True)
    ap.add_argument("--fraction", type=float, required=True, help="corpus fraction the LM is trained on")
    ap.add_argument("--seed", type=int, default=584)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    kept, seen = [], set()
    for line in open(args.hits):
        s = line.strip()
        if s and rng.random() < args.fraction:
            kept.append(s)
            seen.add(s)
    distinct = {line.strip() for line in open(args.hits) if line.strip()}
    kept += sorted(distinct - seen)
    args.out.write_text("\n".join(kept) + "\n")
    print(f"{len(kept)} lines ({len(distinct)} distinct val sentences) -> {args.out}")


if __name__ == "__main__":
    main()
