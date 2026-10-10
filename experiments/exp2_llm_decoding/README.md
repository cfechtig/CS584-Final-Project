# Experiment 2: LLM decoding (Q1) — Ivan

Rescoring and generative error correction of the Experiment 1 N-best lists with LLMs of increasing
size (GPT-2 … ~8B), off-the-shelf and LoRA fine-tuned.

**Inputs:** `outputs/decodes/val__1gram*.jsonl` (each record has `nbest` with `ac`/`ngram`/`llm`
scores, so rescoring = recombining `ac` and `ngram` with a new LLM score). Get them from the team
Drive or regenerate with Experiment 1.
**Outputs:** write predictions as the same JSONL schema (at least `key`, `sentence`, `corpus`,
`session`, `best`) so `scripts/evaluate.py` scores them unchanged.

Note: fine-tuning needs N-best lists for *train* trials too (`rnn_inference.py --split train`, then
`ngram_decode.py`); never tune on val.
