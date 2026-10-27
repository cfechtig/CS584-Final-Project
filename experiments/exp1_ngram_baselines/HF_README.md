---
license: other
pretty_name: CS584 brain-to-text n-gram baseline
tags:
- brain-computer-interface
- speech-decoding
- n-gram
---

# CS584 brain-to-text: Experiment 1 baseline artifacts

Prebuilt artifacts for a course project on phoneme-to-text decoding for intracortical speech BCIs, built on
the T15 Brain-to-Text '25 data and pretrained RNN from
[Card et al. 2024](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text). Code, full documentation and
reproduce commands: the project's `experiments/exp1_ngram_baselines/README.md`. Download with
`python scripts/hf_baseline.py fetch [--lm]` from that repo.

| path | what |
|---|---|
| `logits/val.npz` | pretrained-RNN phoneme logits for the 1,426 val-split trials, with sentence labels |
| `decodes/val__*.jsonl` | scored N-best lists (acoustic, n-gram, OPT-6.7B int8 scores) for each LM, one JSON per trial |
| `ngram_lms/owt2_3gram_1pct_clean_p1e-8/` | Kaldi `TLG.fst` decoding graph: 3-gram on a 1% OpenWebText2 sample with all val sentences removed (baseline) |
| `ngram_lms/owt2_3gram_1pct_asis_p1e-8/` | same, with val-sentence occurrences kept at the paper-like rate |

Val WER (with OPT-6.7B int8 rescoring): 8.09% (clean), 7.69% (as-is); the paper's released predictions: 6.32%.

The 3-grams follow upstream's LM recipe (SRILM, CMUdict vocabulary, entropy pruning at 1e-8, silence
probability 0.9) on text from [OpenWebText2](https://huggingface.co/datasets/segyges/OpenWebText2) (MIT).
Logits and labels are derived from the T15 dataset on
[Dryad](https://datadryad.org/stash/dataset/doi:10.5061/dryad.dncjsxm85); see its license for terms.
