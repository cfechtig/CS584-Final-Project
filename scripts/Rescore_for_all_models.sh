
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT="${1:-$REPO_ROOT/outputs/decodes/val__owt2_3gram_1pct_clean_p1e-8.jsonl}"

models=(
    "gpt2"
    "gpt2-medium"
    "gpt2-large"
    "gpt2-xl"
    "facebook/opt-125m"
    "facebook/opt-350m"
    "facebook/opt-1.3b"
    "facebook/opt-2.7b"
    "facebook/opt-6.7b"
)

for model in "${models[@]}"; do
    echo "Rescoring with ${model}"
    python "$REPO_ROOT/scripts/rescore.py" \
        --input "$INPUT" \
        --model "$model"
done