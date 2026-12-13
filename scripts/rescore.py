"""Rescore an existing N-best JSONL file with a causal language model.

Example:
    python scripts/rescore.py \
        --input outputs/decodes/val__owt2_3gram_1pct_clean_p1e-8.jsonl \
        --model gpt2-medium
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t import ngram, paths  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=paths.DECODES_DIR/"val__owt2_3gram_1pct_clean_p1e-8.jsonl" , help="input N-best JSONL")
    ap.add_argument("--output", type=Path, help="output JSONL; default: add _<model>_rescore")
    ap.add_argument("--model", default="gpt2-medium", help="Hugging Face causal LM identifier")
    ap.add_argument("--precision", choices=["fp16", "int8"], default="fp16")
    ap.add_argument("--gpu-mem", default=None)
    ap.add_argument("--alpha", type=float, default=0.55)
    ap.add_argument("--acoustic-scale", type=float, default=0.325)
    ap.add_argument("--length-penalty", type=float, default=0.0)
    ap.add_argument("--limit", type=int, help="only process the first N trials")
    args = ap.parse_args()

    if not 0 <= args.alpha <= 1:
        ap.error("--alpha must be between 0 and 1")
    if args.input.suffix != ".jsonl":
        ap.error("--input must be a .jsonl file")
    output = args.output or args.input.with_name(
        f"{args.input.stem}_{args.model.replace('/', '_')}_rescore.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer = ngram.load_llm(
        model_name=args.model, precision=args.precision, gpu_mem=args.gpu_mem)
    llm = (model, tokenizer)

    with args.input.open() as source, output.open("w") as destination:
        for index, line in enumerate(source):
            if args.limit is not None and index >= args.limit:
                break
            if not line.strip():
                continue
            record = json.loads(line)
            nbest = record.get("nbest")
            if not nbest:
                raise ValueError(f"record {index} has no non-empty nbest list")
            hypotheses = [str(candidate["sentence"]) for candidate in nbest]
            llm_scores = ngram.rescore_hypotheses(llm, hypotheses, args.length_penalty)
            for candidate, score in zip(nbest, llm_scores):
                candidate["llm"] = float(score)
                candidate["total"] = float(
                    args.acoustic_scale * float(candidate["ac"])
                    + (1 - args.alpha) * float(candidate["ngram"])
                    + args.alpha * float(candidate["llm"]))
            nbest.sort(key=lambda candidate: candidate["total"], reverse=True)
            record["best"] = nbest[0]["sentence"]
            destination.write(json.dumps(record) + "\n")

    config = {
        "input": str(args.input),
        "model": args.model,
        "precision": args.precision,
        "alpha": args.alpha,
        "acoustic_scale": args.acoustic_scale,
        "length_penalty": args.length_penalty,
    }
    output.with_suffix(".config.json").write_text(json.dumps(config, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()