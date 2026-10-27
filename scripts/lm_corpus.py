"""LM step 1: OpenWebText2 -> normalized sentence buckets + a val-overlap report.

    python scripts/lm_corpus.py --tar ~/.cache/b2t/lm_build/openwebtext2.jsonl.zst.tar \
        --out ~/.cache/b2t/lm_build/owt2 --refs outputs/logits/val.npz

One pass over the full corpus (17M documents). Every document is normalized with upstream's
`format_lm_data.py` rules (b2t.lm_text). Then:
  - a seeded random `--sample` fraction of documents is written to buckets/NN.txt (1% of the corpus
    each), so a corpus of k% is just buckets 00..k-1 and bigger corpora contain smaller ones;
  - every sentence is checked against the val references. Matches are left OUT of the buckets and
    written instead to val_hits.txt (one line per occurrence anywhere in OpenWebText2), so
      clean LM   = buckets
      as-is LM   = buckets + val_hits.txt   (the val exposure the paper's full-corpus LM had)
  - overlap.json records, per val sentence, how often it occurs in the corpus.

Get the corpus (29 GB, MIT) from https://huggingface.co/datasets/segyges/OpenWebText2.
Test-split sentences are not public, so only val is checked. Env: b2txt25_lm.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t.lm_text import clean_document, match_key  # noqa: E402

N_BUCKETS = 100
_refs: set[str] = set()


def _init(refs):
    global _refs
    _refs = refs


def _process(batch):
    """batch: list of (bucket or -1, text). Returns [(bucket, kept sentences, val hits)]."""
    out = []
    for bucket, text in batch:
        kept, hits = [], []
        for s in clean_document(text):
            (hits if s in _refs else kept).append(s)
        out.append((bucket, kept if bucket >= 0 else [], hits))
    return out


def drop_page_cache(*files):
    """Tell the kernel we're done with these files' pages. Without this, streaming 29 GB fills the page
    cache, and on WSL2 that memory isn't returned to Windows (the host ran out of RAM)."""
    if not hasattr(os, "posix_fadvise"):
        return
    for f in files:
        f.flush()
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def iter_documents(tar_path: Path, raw_file):
    import zstandard
    with tarfile.open(fileobj=raw_file, mode="r|") as tar:
        for member in tar:
            if not member.name.endswith(".jsonl.zst"):
                continue
            raw = tar.extractfile(member)
            reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
            for line in reader:
                if line.strip():
                    yield json.loads(line)["text"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tar", type=Path, required=True, help="openwebtext2.jsonl.zst.tar")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--refs", type=Path, required=True, help="logits .npz whose `sentence` metadata is the val set")
    ap.add_argument("--sample", type=float, default=0.10, help="fraction of documents written to buckets")
    ap.add_argument("--seed", type=int, default=584)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--limit-docs", type=int, help="stop after N documents (smoke test)")
    args = ap.parse_args()

    meta = np.load(args.refs, allow_pickle=False)
    val = [str(s) for s in meta["sentence"]]
    val_corpus = [str(c) for c in meta["corpus"]]
    refs = {match_key(s) for s in val}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "buckets").mkdir(exist_ok=True)
    n_used = int(round(args.sample * N_BUCKETS))
    bucket_files = [open(args.out / "buckets" / f"{b:02d}.txt", "w") for b in range(n_used)]
    hits_file = open(args.out / "val_hits.txt", "w")
    hit_counts: Counter = Counter()
    rng = np.random.default_rng(args.seed)
    raw_tar = open(args.tar, "rb")

    def batches(size=256):
        batch = []
        for i, text in enumerate(iter_documents(args.tar, raw_tar)):
            if args.limit_docs and i >= args.limit_docs:
                break
            b = int(rng.integers(N_BUCKETS))  # one draw per document, so buckets are reproducible
            batch.append((b if b < n_used else -1, text))
            if len(batch) == size:
                yield batch
                batch = []
        if batch:
            yield batch

    t0, n_docs, n_sents = time.time(), 0, 0
    with mp.Pool(args.workers, initializer=_init, initargs=(refs,)) as pool:
        for results in pool.imap(_process, batches(), chunksize=4):
            for bucket, kept, hits in results:
                n_docs += 1
                if kept:
                    bucket_files[bucket].write("\n".join(s.upper() for s in kept) + "\n")
                    n_sents += len(kept)
                for h in hits:
                    hits_file.write(h.upper() + "\n")
                    hit_counts[h] += 1
            if n_docs % 100_000 < 256:
                drop_page_cache(raw_tar, hits_file, *bucket_files)
                print(f"{n_docs:>10,} docs  {n_sents:>12,} sentences kept  {sum(hit_counts.values()):>6} val hits"
                      f"  {time.time() - t0:7.0f}s", flush=True)
    for f in bucket_files + [hits_file]:
        f.close()

    per_sentence = [hit_counts.get(match_key(s), 0) for s in val]
    by_corpus: dict[str, list[int]] = {}
    for c, n in zip(val_corpus, per_sentence):
        by_corpus.setdefault(c, []).append(n)
    report = {
        "n_documents": n_docs, "sample": args.sample, "seed": args.seed, "sentences_in_buckets": n_sents,
        "val_trials": len(val),
        "val_trials_in_corpus": sum(n > 0 for n in per_sentence),
        "val_trials_in_corpus_by_corpus": {c: [sum(n > 0 for n in v), len(v)] for c, v in by_corpus.items()},
        "val_hit_occurrences": sum(hit_counts.values()),
        "note": "occurrences_by_key: how often each val sentence occurs, as a whole cleaned sentence, in all "
                "OpenWebText2 documents. Copy to results/owt2_val_overlap.json for evaluate.py --overlap.",
        "occurrences_by_key": dict(zip((str(k) for k in meta["key"]), per_sentence)),
    }
    (args.out / "overlap.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "occurrences_by_key"}, indent=2))


if __name__ == "__main__":
    main()
