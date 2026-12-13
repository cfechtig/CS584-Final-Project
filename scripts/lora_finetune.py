"""Supervised LoRA fine-tuning from train-split N-best JSONL records.

Example:
    python scripts/lora_finetune.py \
        --input outputs/decodes/train__owt2_3gram_1pct_clean_p1e-8.jsonl \
        --model facebook/opt-125m \
        --output outputs/lora/opt-125m
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b2t.lora import default_lora_targets, format_nbest_prompt  # noqa: E402


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open() as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            reference = str(record.get("sentence", "")).strip()
            if not reference:
                raise ValueError(f"{path}:{line_number} has no reference sentence")
            record["sentence"] = reference
            records.append(record)
    if not records:
        raise ValueError(f"no records found in {path}")
    return records


def split_by_reference(records: list[dict], dev_fraction: float, seed: int):
    """Split by normalized reference so identical transcripts cannot cross partitions."""
    from b2t.metrics import normalize_text

    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(normalize_text(record["sentence"]), []).append(record)
    references = list(groups)
    random.Random(seed).shuffle(references)
    n_dev = min(len(references) - 1, round(len(references) * dev_fraction))
    dev_references = set(references[:n_dev])
    train_records = [r for key, group in groups.items() if key not in dev_references for r in group]
    dev_records = [r for key, group in groups.items() if key in dev_references for r in group]
    return train_records, dev_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="train-split N-best JSONL (never use val/test)")
    parser.add_argument("--model", required=True, help="Hugging Face causal-LM model ID or local path")
    parser.add_argument("--output", type=Path, required=True, help="directory for the trained adapter")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", help="comma-separated module names; defaults for OPT/GPT-2")
    parser.add_argument("--n-candidates", type=int, default=20)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--max-target-tokens", type=int, default=96)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1, help="per-device batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="limit records for a smoke test")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    if args.rank < 1 or args.max_seq_length < 2 or args.max_target_tokens < 1:
        parser.error("rank, max-seq-length, and max-target-tokens must be positive")
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("batch size and gradient accumulation steps must be positive")
    if not 0 <= args.dev_fraction < 1:
        parser.error("--dev-fraction must be in [0, 1)")
    if args.n_candidates < 1:
        parser.error("--n-candidates must be positive")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    records = load_records(args.input)
    if args.limit is not None:
        records = records[:args.limit]
    train_records, dev_records = split_by_reference(records, args.dev_fraction, args.seed)
    print(f"Loaded {len(records)} examples: {len(train_records)} train, {len(dev_records)} dev")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define an EOS token to use as padding")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_type = AutoConfig.from_pretrained(args.model).model_type
    if args.target_modules:
        target_modules = [module.strip() for module in args.target_modules.split(",") if module.strip()]
        fan_in_fan_out = model_type == "gpt2"
    else:
        target_modules, fan_in_fan_out = default_lora_targets(model_type)
    if not target_modules:
        parser.error("--target-modules cannot be empty")

    use_cuda = torch.cuda.is_available()
    model_kwargs = {}
    if use_cuda:
        model_kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        fan_in_fan_out=fan_in_fan_out,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    class NBestDataset(torch.utils.data.Dataset):
        def __init__(self, examples: list[dict]):
            self.items = []
            eos = tokenizer.eos_token_id
            for record in examples:
                prompt = format_nbest_prompt(record, args.n_candidates)
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                target_ids = tokenizer(record["sentence"], add_special_tokens=False)["input_ids"]
                target_ids = target_ids[: min(args.max_target_tokens, args.max_seq_length - 1)]
                if eos is not None and (not target_ids or target_ids[-1] != eos):
                    target_ids.append(eos)
                target_ids = target_ids[: args.max_seq_length - 1]
                prompt_budget = max(1, args.max_seq_length - len(target_ids))
                prompt_ids = prompt_ids[:prompt_budget]
                input_ids = prompt_ids + target_ids
                self.items.append({
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": [-100] * len(prompt_ids) + target_ids,
                })

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return self.items[index]

    class CausalLMCollator:
        def __call__(self, features):
            width = max(len(item["input_ids"]) for item in features)
            input_ids = torch.full((len(features), width), tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(features), width), dtype=torch.long)
            labels = torch.full((len(features), width), -100, dtype=torch.long)
            for row, item in enumerate(features):
                length = len(item["input_ids"])
                input_ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
                attention_mask[row, :length] = 1
                labels[row, :length] = torch.tensor(item["labels"], dtype=torch.long)
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    train_dataset = NBestDataset(train_records)
    if not train_dataset:
        raise ValueError("training dataset is empty after splitting")
    dev_dataset = NBestDataset(dev_records) if dev_records else None
    args.output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=0.01,
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch" if dev_dataset else "no",
        label_names=["labels"],
        load_best_model_at_end=bool(dev_dataset),
        metric_for_best_model="eval_loss" if dev_dataset else None,
        greater_is_better=False if dev_dataset else None,
        save_total_limit=2,
        fp16=use_cuda,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        data_collator=CausalLMCollator(),
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)
    config = {
        "base_model": args.model,
        "training_input": str(args.input),
        "n_train": len(train_records),
        "n_dev": len(dev_records),
        "rank": args.rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "n_candidates": args.n_candidates,
        "max_seq_length": args.max_seq_length,
        "max_target_tokens": args.max_target_tokens,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "seed": args.seed,
        "train_log": trainer.state.log_history,
    }
    (args.output / "training_config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved adapter and tokenizer to {args.output}")


if __name__ == "__main__":
    main()
