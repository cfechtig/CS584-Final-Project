# Experiment 1: n-gram baselines (Q1) — Charlie

WFST beam search with an n-gram LM, optionally followed by OPT-6.7B rescoring, on the pretrained
RNN's val-split posteriors. Produces the N-best lists that Experiment 2 rescores/corrects.

## Reproduce

```bash
# b2txt25
python scripts/rnn_inference.py --split val                         # -> outputs/logits/val.npz
python scripts/evaluate.py outputs/logits/val.npz                   # greedy PER
python scripts/evaluate.py nejm-brain-to-text/model_training/rnn_baseline_submission_file_valsplit.csv \
    --refs outputs/logits/val.npz --save exp1_upstream_reference_csv

# b2txt25_lm (Linux/WSL)
python scripts/ngram_decode.py --logits outputs/logits/val.npz --lm 1gram
python scripts/evaluate.py outputs/decodes/val__1gram.jsonl --save exp1_1gram
python scripts/ngram_decode.py --logits outputs/logits/val.npz --lm 1gram --opt int8
python scripts/evaluate.py outputs/decodes/val__1gram_opt-int8.jsonl --save exp1_1gram_opt-int8
```

Decoder settings are upstream's published command (`acoustic_scale=0.325, blank_penalty=90,
alpha=0.55, nbest=100`).

OPT-6.7B runs in **8-bit** (`--opt int8`, ~7 GB VRAM, about 10 min for val on an RTX 3080).
Upstream used fp16, so the LLM scores differ slightly. (fp16 needs ~13.4 GB; `--opt fp16 --gpu-mem 10GiB` offloads the rest to CPU.)

**Why 1-gram is far from 6.32%:** OPT picks close to the best available candidate (21.1% vs. a 19.5%
oracle), but the 1-gram N-best lists are mostly spelling variants of one phoneme string ("see" / "sci" /
"cie"), and the ground-truth sentence appears in only 33% of them. Matching the published number needs
the 3-gram or 5-gram LM to produce better candidates.

## Results (val, 1,426 trials)

| system | PER | WER | CER | N-best oracle WER |
|---|---|---|---|---|
| RNN greedy (no LM) | 10.18% | – | – | – |
| upstream released predictions (LM unknown, likely 5-gram + OPT) | – | 6.32% | 4.24% | – |
| 1-gram | – | 40.06% | 19.66% | 19.51% |
| 1-gram + OPT-6.7B (int8) | – | 21.14% | 11.82% | 19.51% |

3-gram (~60 GB RAM) and 5-gram (~300 GB RAM) need a large-memory machine.
