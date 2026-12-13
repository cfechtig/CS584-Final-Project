"""Prompt formatting and LoRA model defaults for Experiment 2."""
from __future__ import annotations


def format_nbest_prompt(record: dict, n_candidates: int = 20) -> str:
    """Format one decoder record as a causal-LM transcript-correction prompt."""
    candidates = record.get("nbest")
    if not candidates:
        raise ValueError(f"record {record.get('key', '<unknown>')} has no N-best candidates")
    if n_candidates < 1:
        raise ValueError("n_candidates must be positive")

    lines = []
    for rank, candidate in enumerate(candidates[:n_candidates], start=1):
        sentence = str(candidate.get("sentence", "")).strip()
        if not sentence:
            continue
        scores = []
        for field in ("ac", "ngram"):
            if field in candidate:
                scores.append(f"{field}={float(candidate[field]):.3f}")
        score_text = f" ({', '.join(scores)})" if scores else ""
        lines.append(f"{rank}. {sentence}{score_text}")
    if not lines:
        raise ValueError(f"record {record.get('key', '<unknown>')} has no usable candidates")

    return (
        "Correct the transcript using the ranked speech-recognition hypotheses below. "
        "Return only the corrected transcript.\n"
        "Hypotheses:\n"
        + "\n".join(lines)
        + "\nCorrected transcript:"
    )


def default_lora_targets(model_type: str) -> tuple[list[str], bool]:
    """Return (target modules, fan_in_fan_out) for the supported model families."""
    if model_type == "opt":
        return ["q_proj", "v_proj"], False
    if model_type == "gpt2":
        return ["c_attn"], True
    raise ValueError(
        f"no default LoRA target modules for model_type={model_type!r}; "
        "pass --target-modules explicitly"
    )
