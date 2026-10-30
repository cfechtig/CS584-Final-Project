"""Stage 3: score decoded sentences against ground truth (val split).

    python scripts/evaluate.py outputs/decodes/val__1gram_opt.jsonl
    python scripts/evaluate.py nejm-brain-to-text/model_training/rnn_baseline_submission_file_valsplit.csv \
        --refs outputs/logits/val.npz          # submission-format CSV (id,text), matched by row order
    python scripts/evaluate.py outputs/logits/val.npz   # greedy no-LM phoneme error rate only
    python scripts/evaluate.py outputs/decodes/val__1gram.jsonl --override   # + LM-override metrics (b2t/override.py)

Prints aggregate WER/CER with breakdowns by corpus and session; `--save NAME` writes results/NAME.json.
Env: either.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t import metrics, paths  # noqa: E402
from b2t.logits_io import LogitsFile  # noqa: E402
from b2t.override import override_report  # noqa: E402
from b2t.phonemes import greedy_ctc_decode  # noqa: E402


def load_predictions(path: Path, refs: Path | None):
    """Returns (refs, hyps, corpus, session, key) lists."""
    if path.suffix == ".jsonl":
        recs = [json.loads(l) for l in open(path) if l.strip()]
        return ([r["sentence"] for r in recs], [r["best"] for r in recs],
                [r["corpus"] for r in recs], [r["session"] for r in recs], [r["key"] for r in recs])
    if path.suffix == ".csv":
        import pandas as pd
        if refs is None:
            sys.exit("--refs <logits.npz> is required to score a CSV")
        hyps = pd.read_csv(path).sort_values("id")["text"].fillna("").tolist()
        m = LogitsFile(refs).meta
        assert len(hyps) == len(m["sentence"]), f"{len(hyps)} predictions vs {len(m['sentence'])} references"
        return (list(map(str, m["sentence"])), hyps, list(map(str, m["corpus"])), list(map(str, m["session"])),
                list(map(str, m["key"])))
    raise ValueError(f"unsupported file type: {path}")


def nbest_oracle(path: Path) -> dict | None:
    """Lowest WER achievable by picking the best candidate from each N-best list (upper bound for rescoring)."""
    if path.suffix != ".jsonl":
        return None
    recs = [json.loads(l) for l in open(path) if l.strip()]
    if not all(r.get("nbest") for r in recs):
        return None
    edits = [min((metrics.word_edits(r["sentence"], c["sentence"]) for c in r["nbest"]), key=lambda e: e[0])
             for r in recs]
    return {"oracle_wer": metrics.aggregate(edits),
            "gt_in_nbest": sum(e[0] == 0 for e in edits) / len(recs),
            "mean_nbest_size": sum(len(r["nbest"]) for r in recs) / len(recs)}


def phoneme_error_rate(path: Path) -> dict:
    lf = LogitsFile(path)
    edits = [metrics.seq_edits(lf.phoneme_ids(i), greedy_ctc_decode(lf[i])) for i in range(len(lf))]
    return {"per_greedy": metrics.aggregate(edits), "n_trials": len(lf)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path, help=".jsonl from ngram_decode.py, submission .csv, or logits .npz")
    ap.add_argument("--refs", type=Path, help="logits .npz providing references for a .csv")
    ap.add_argument("--save", help="write results/<NAME>.json")
    ap.add_argument("--overlap", type=Path, nargs="?", const=paths.RESULTS_DIR / "owt2_val_overlap.json",
                    help="also split WER by whether the sentence occurs in the LM corpus "
                         "(default file: results/owt2_val_overlap.json, from scripts/lm_corpus.py)")
    ap.add_argument("--override", type=Path, nargs="?", const=paths.LOGITS_DIR / "val.npz",
                    help="also compute LM-override metrics against these RNN logits "
                         "(default file: outputs/logits/val.npz; see b2t/override.py)")
    ap.add_argument("--no-fluency", action="store_true",
                    help="with --override: skip the GPT-2 fluency check on Random trials (faster)")
    args = ap.parse_args()

    if args.predictions.suffix == ".npz":
        result = phoneme_error_rate(args.predictions)
        print(f"Greedy PER: {100 * result['per_greedy']:.2f}% over {result['n_trials']} trials")
    else:
        refs, hyps, corpus, session, keys = load_predictions(args.predictions, args.refs)
        result = {
            "source": str(args.predictions),
            "overall": metrics.error_rates(refs, hyps),
            "by_corpus": metrics.breakdown(corpus, refs, hyps),
            "by_session": metrics.breakdown(session, refs, hyps),
        }
        if args.overlap:
            occ = json.loads(args.overlap.read_text())["occurrences_by_key"]
            groups = ["in_lm_corpus" if occ[k] > 0 else "not_in_lm_corpus" for k in keys]
            result["by_lm_corpus_overlap"] = metrics.breakdown(groups, refs, hyps)
        if args.override:
            records = [dict(key=k, corpus=c, sentence=r, best=h)
                       for k, c, r, h in zip(keys, corpus, refs, hyps)]
            result["override"] = override_report(records, LogitsFile(args.override), fluency=not args.no_fluency)
        oracle = nbest_oracle(args.predictions)
        if oracle:
            result["nbest"] = oracle
        o = result["overall"]
        print(f"WER {100 * o['wer']:.2f}%   CER {100 * o['cer']:.2f}%   ({o['n_trials']} trials)")
        if oracle:
            print(f"N-best: oracle WER {100 * oracle['oracle_wer']:.2f}%, ground truth in list for "
                  f"{100 * oracle['gt_in_nbest']:.1f}% of trials, mean size {oracle['mean_nbest_size']:.0f}")
        print("By corpus:")
        for g, r in result["by_corpus"].items():
            print(f"  {g:<20} WER {100 * r['wer']:6.2f}%  CER {100 * r['cer']:6.2f}%  n={r['n_trials']}")
        if args.overlap:
            print("By LM-corpus overlap:")
            for g, r in result["by_lm_corpus_overlap"].items():
                print(f"  {g:<20} WER {100 * r['wer']:6.2f}%  CER {100 * r['cer']:6.2f}%  n={r['n_trials']}")
        if args.override:
            ov = result["override"]
            o = ov["overall"]
            print(f"LM override: drift {100 * o['drift']:.2f}%   helped {100 * o['helped_rate']:.1f}%   "
                  f"hurt {100 * o['hurt_rate']:.1f}%   (conversion floor {100 * ov['conversion_floor_per']:.2f}%)")
            print("By RNN-confidence quartile (Q1 = most confident):")
            for q, r in ov["by_entropy_quartile"].items():
                print(f"  {q}  WER {100 * r['wer']:6.2f}%  drift {100 * r['drift']:6.2f}%  "
                      f"hurt {100 * r['hurt_rate']:5.1f}%  n={r['n_trials']}")
            for name, f in ov.get("fluency", {}).items():
                print(f"Fluency gain, {name} error trials: {f['mean_gain']:+.3f} nats/token "
                      f"(95% CI {f['ci95'][0]:+.3f} to {f['ci95'][1]:+.3f}), "
                      f"more fluent than truth {100 * f['more_fluent_rate']:.1f}%, n={f['n_trials']}")

    if args.save:
        paths.RESULTS_DIR.mkdir(exist_ok=True)
        out = paths.RESULTS_DIR / f"{args.save}.json"
        out.write_text(json.dumps(result, indent=2))
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
