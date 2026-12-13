

for f in outputs/decodes/val__*.jsonl; do
    name=$(basename "$f" .jsonl)
    python scripts/evaluate.py "$f" --save "check_${name}"
done