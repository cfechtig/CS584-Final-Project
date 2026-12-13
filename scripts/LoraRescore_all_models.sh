
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_INPUT="$REPO_ROOT/outputs/decodes/train__owt2_3gram_1pct_clean_p1e-8.jsonl"
VAL_INPUT="$REPO_ROOT/outputs/decodes/val__owt2_3gram_1pct_clean_p1e-8.jsonl"
LM="owt2_3gram_1pct_clean_p1e-8"
RNN_ENV="${B2T_RNN_ENV:-b2txt25}"
LM_ENV="${B2T_LM_ENV:-b2txt25_lm}"
FETCH_LM=false
LIMIT=""
RUN_RESCORE=true
models=()

run_in_env() {
    local env_name="$1"
    shift
    conda run --no-capture-output -n "$env_name" python "$@"
}

usage() {
    cat <<EOF
Usage: bash scripts/LoraRescore_all_models.sh [options]

Runs train N-best preparation if needed, then for each model:
  optional baseline rescoring -> LoRA fine-tuning -> validation generation -> evaluation

Options:
  --train-input PATH  Train N-best JSONL (default: $TRAIN_INPUT)
  --val-input PATH    Validation N-best JSONL (default: $VAL_INPUT)
  --lm NAME           N-gram LM for preparing missing N-best files (default: $LM)
  --fetch-lm          Fetch the baseline artifacts and LM if the default LM is missing (~2.1 GB)
  --model ID          Model to run; repeat to select multiple (default: all configured models)
  --limit N           Limit examples/trials for a smoke test
  --no-rescore        Skip the base-model rescoring comparison
  -h, --help          Show this help

Set B2T_LORA_RUN_ID to choose the output run name; otherwise a timestamp is used.
The runner uses Conda envs '$RNN_ENV' (RNN/LoRA/evaluation) and '$LM_ENV' (WFST decode).
EOF
}

while (($#)); do
    case "$1" in
        --train-input)
            [[ $# -ge 2 ]] || { echo "Missing value for --train-input" >&2; exit 2; }
            TRAIN_INPUT="$2"
            shift 2
            ;;
        --val-input)
            [[ $# -ge 2 ]] || { echo "Missing value for --val-input" >&2; exit 2; }
            VAL_INPUT="$2"
            shift 2
            ;;
        --lm)
            [[ $# -ge 2 ]] || { echo "Missing value for --lm" >&2; exit 2; }
            LM="$2"
            shift 2
            ;;
        --fetch-lm)
            FETCH_LM=true
            shift
            ;;
        --model)
            [[ $# -ge 2 ]] || { echo "Missing value for --model" >&2; exit 2; }
            models+=("$2")
            shift 2
            ;;
        --limit)
            [[ $# -ge 2 ]] || { echo "Missing value for --limit" >&2; exit 2; }
            [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "--limit must be a positive integer" >&2; exit 2; }
            LIMIT="$2"
            shift 2
            ;;
        --no-rescore)
            RUN_RESCORE=false
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ((${#models[@]} == 0)); then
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
fi

RUN_ID="${B2T_LORA_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
[[ "$RUN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || {
    echo "B2T_LORA_RUN_ID may contain only letters, numbers, '.', '_' and '-'" >&2
    exit 2
}
RUN_DIR="$REPO_ROOT/outputs/lora/$RUN_ID"
if [[ -e "$RUN_DIR" ]]; then
    echo "Run output already exists: $RUN_DIR" >&2
    echo "Set a new B2T_LORA_RUN_ID to avoid overwriting it." >&2
    exit 1
fi
if ! command -v conda >/dev/null 2>&1; then
    echo "Conda is required to run the pipeline in its documented environments." >&2
    echo "Install/setup them with envs/setup_rnn_env.sh and envs/setup_lm_env.sh." >&2
    exit 1
fi

if [[ "$LM" == "owt2_3gram_1pct_clean_p1e-8" ]]; then
    DATA_DIR="${B2T_DATA_DIR:-$REPO_ROOT/nejm-brain-to-text/data}"
    NGRAM_DIR="${B2T_NGRAM_DIR:-$DATA_DIR/ngram_lms}"
    if [[ ! -f "$NGRAM_DIR/$LM/TLG.fst" ]]; then
        if [[ "$FETCH_LM" == true ]]; then
            echo "Fetching baseline logits, N-best files, and n-gram LM (~2.1 GB)..."
            run_in_env "$RNN_ENV" "$REPO_ROOT/scripts/hf_baseline.py" fetch --lm
        else
            echo "Missing n-gram graph: $NGRAM_DIR/$LM/TLG.fst" >&2
            echo "Fetch the baseline LM with:" >&2
            echo "  conda run -n \"$RNN_ENV\" python \"$REPO_ROOT/scripts/hf_baseline.py\" fetch --lm" >&2
            echo "Or rerun this script with --fetch-lm to download it (~2.1 GB)." >&2
            exit 1
        fi
    fi
fi

if [[ ! -f "$VAL_INPUT" && ! -f "$REPO_ROOT/outputs/logits/val.npz" ]]; then
    echo "Missing validation N-best file and logits: $VAL_INPUT, $REPO_ROOT/outputs/logits/val.npz" >&2
    echo "Fetch the project's baseline artifacts or generate validation logits first." >&2
    exit 1
fi

limit_args=()
if [[ -n "$LIMIT" ]]; then
    limit_args=(--limit "$LIMIT")
fi

if [[ -n "$LIMIT" && ! -f "$TRAIN_INPUT" ]]; then
    TRAIN_INPUT="$RUN_DIR/prepared/train_nbest.jsonl"
fi
if [[ -n "$LIMIT" && ! -f "$VAL_INPUT" ]]; then
    VAL_INPUT="$RUN_DIR/prepared/val_nbest.jsonl"
fi
mkdir -p "$RUN_DIR/prepared"

TRAIN_LOGITS="$REPO_ROOT/outputs/logits/train.npz"
if [[ -n "$LIMIT" && "$TRAIN_INPUT" == "$RUN_DIR/prepared/train_nbest.jsonl" ]]; then
    TRAIN_LOGITS="$RUN_DIR/prepared/train.npz"
fi
if [[ ! -f "$TRAIN_INPUT" ]]; then
    if [[ ! -f "$TRAIN_LOGITS" ]]; then
        echo "Preparing train logits from the labeled train split..."
        run_in_env "$RNN_ENV" "$REPO_ROOT/scripts/rnn_inference.py" \
            --split train --out "$TRAIN_LOGITS" "${limit_args[@]}"
    fi
    echo "Decoding train logits with LM '$LM'..."
    run_in_env "$LM_ENV" "$REPO_ROOT/scripts/ngram_decode.py" \
        --logits "$TRAIN_LOGITS" --lm "$LM" --out "$TRAIN_INPUT" "${limit_args[@]}"
fi

if [[ ! -f "$VAL_INPUT" ]]; then
    VAL_LOGITS="$REPO_ROOT/outputs/logits/val.npz"
    if [[ ! -f "$VAL_LOGITS" ]]; then
        echo "Missing validation N-best file and logits: $VAL_INPUT, $VAL_LOGITS" >&2
        echo "Fetch the project's baseline artifacts or generate validation logits first." >&2
        exit 1
    fi
    echo "Decoding validation logits with LM '$LM'..."
    run_in_env "$LM_ENV" "$REPO_ROOT/scripts/ngram_decode.py" \
        --logits "$VAL_LOGITS" --lm "$LM" --out "$VAL_INPUT" "${limit_args[@]}"
fi

mkdir -p "$RUN_DIR/adapters" "$REPO_ROOT/outputs/decodes"

for model in "${models[@]}"; do
    tag="${model//\//_}"
    adapter="$RUN_DIR/adapters/$tag"
    rescore_output="$REPO_ROOT/outputs/decodes/${RUN_ID}_${tag}_rescore.jsonl"
    lora_output="$REPO_ROOT/outputs/decodes/${RUN_ID}_${tag}_lora.jsonl"

    echo "=== ${model}: base-model rescore ==="
    if [[ "$RUN_RESCORE" == true ]]; then
        run_in_env "$LM_ENV" "$REPO_ROOT/scripts/rescore.py" \
            --input "$VAL_INPUT" --model "$model" --output "$rescore_output" \
            "${limit_args[@]}"
        run_in_env "$RNN_ENV" "$REPO_ROOT/scripts/evaluate.py" "$rescore_output" \
            --save "${RUN_ID}_${tag}_rescore"
    else
        echo "Skipped (--no-rescore)"
    fi

    echo "=== ${model}: LoRA fine-tuning ==="
    run_in_env "$RNN_ENV" "$REPO_ROOT/scripts/lora_finetune.py" \
        --input "$TRAIN_INPUT" --model "$model" --output "$adapter" \
        "${limit_args[@]}"

    echo "=== ${model}: LoRA validation generation ==="
    run_in_env "$RNN_ENV" "$REPO_ROOT/scripts/lora_generate.py" \
        --input "$VAL_INPUT" --model "$model" --adapter "$adapter" \
        --output "$lora_output" "${limit_args[@]}"
    run_in_env "$RNN_ENV" "$REPO_ROOT/scripts/evaluate.py" "$lora_output" \
        --save "${RUN_ID}_${tag}_lora"
done

echo "Completed run '$RUN_ID'. Adapters: $RUN_DIR/adapters"
echo "Predictions: $REPO_ROOT/outputs/decodes/${RUN_ID}_*_{rescore,lora}.jsonl"
echo "Metrics: $REPO_ROOT/results/${RUN_ID}_*_*.json"