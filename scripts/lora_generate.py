"""Generate validation predictions from a base causal LM and a trained PEFT adapter."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t.lora import format_nbest_prompt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="validation N-best JSONL")
    parser.add_argument("--model", required=True, help="base model ID/path used for training")
    parser.add_argument("--adapter", type=Path, required=True, help="saved PEFT adapter directory")
    parser.add_argument("--output", type=Path, required=True, help="prediction JSONL path")
    parser.add_argument("--n-candidates", type=int, default=20)
    parser.add_argument("--max-input-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--limit", type=int, help="limit records for a smoke test")
    args = parser.parse_args()
    if args.n_candidates < 1 or args.max_input_tokens < 1 or args.max_new_tokens < 1:
        parser.error("candidate and token limits must be positive")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base_model, args.adapter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    model.config.pad_token_id = tokenizer.pad_token_id

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open() as source, args.output.open("w") as destination:
        for index, line in enumerate(source):
            if args.limit is not None and index >= args.limit:
                break
            if not line.strip():
                continue
            record = json.loads(line)
            prompt = format_nbest_prompt(record, args.n_candidates)
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_input_tokens,
            ).to(device)
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
            record["best"] = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            destination.write(json.dumps(record) + "\n")
    config = {
        "input": str(args.input),
        "base_model": args.model,
        "adapter": str(args.adapter),
        "n_candidates": args.n_candidates,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
    }
    args.output.with_suffix(".config.json").write_text(json.dumps(config, indent=2))
    print(f"Wrote predictions to {args.output}")


if __name__ == "__main__":
    main()
