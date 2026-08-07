#!/usr/bin/env bash

# Run the six prompt/repair variants against the six requested Ollama models.
# Runs are intentionally sequential so Ollama does not load several large
# models at once. Each invocation writes its normal JSONL/summary/report plus a
# timestamped terminal log.

set -uo pipefail

dataset="${PATCHPYLOT_DATASET:-data/sampled/humaneval_eval/humanevalpack-python.jsonl}"
limit="${PATCHPYLOT_SMOKE_LIMIT:-5}"
max_tokens="${PATCHPYLOT_MAX_TOKENS:-1024}"
repair_attempts="${PATCHPYLOT_REPAIR_ATTEMPTS:-10}"
reasoning_level="${LLM_REASONING_LEVEL:-low}"

models=(
  "qwen2.5-coder:latest"
  "phi4:latest"
  "gemma3:27b"
  # "qwen3:8b"
  # "gpt-oss:latest"
  # "gemma4:31b"
)

prompt_variants=("zero-shot" "few-shot" "cot")
paper_variants=("self-repair" "mu-fix")
guidance_variants=("raw" "heuristics" "llm")

if ! command -v ollama >/dev/null 2>&1; then
  echo "ollama is required but was not found on PATH" >&2
  exit 1
fi

if [[ ! -f "$dataset" ]]; then
  echo "Dataset not found: $dataset" >&2
  exit 1
fi

slug_model() {
  printf '%s' "$1" | tr ':' '-'
}

run_variant() {
  local model="$1"
  local prompt_variant="$2"
  local guidance="${3:-}"
  local model_slug
  local variant_slug
  local log_dir
  local log_path
  local status

  model_slug="$(slug_model "$model")"
  variant_slug="${prompt_variant//-/_}"
  if [[ "$prompt_variant" == "patchpylot" ]]; then
    log_dir="results/$model_slug/patchpylot/repair/$guidance"
  elif [[ "$prompt_variant" == "self-repair" || "$prompt_variant" == "mu-fix" ]]; then
    log_dir="results/$model_slug/$variant_slug/repair"
  else
    log_dir="results/$model_slug/$variant_slug"
  fi
  mkdir -p "$log_dir"
  log_path="$log_dir/smoke_$(date +%Y%m%d_%H%M%S).log"

  echo
  echo "===== model=$model variant=$prompt_variant guidance=${guidance:-none} ====="

  if ! ollama show "$model" >/dev/null 2>&1; then
    echo "SKIP: Ollama model is unavailable: $model" | tee "$log_path"
    return 1
  fi

  if [[ "$prompt_variant" == "patchpylot" || "$prompt_variant" == "self-repair" || "$prompt_variant" == "mu-fix" ]]; then
    LLM_REASONING_LEVEL="$reasoning_level" uv run python scripts/run_humaneval_py.py \
      --dataset "$dataset" \
      --limit "$limit" \
      --prompt-variant "$prompt_variant" \
      --repair-mode repair \
      --repair-guidance "$guidance" \
      --conversation-mode conversational \
      --model "$model" \
      --repair-attempts "$repair_attempts" \
      --max-tokens "$max_tokens" \
      --llm-timeout 300 \
      --test-timeout 10 \
      --eval-workers 16 \
      2>&1 | tee "$log_path"
  else
    LLM_REASONING_LEVEL="$reasoning_level" uv run python scripts/run_humaneval_py.py \
      --dataset "$dataset" \
      --limit "$limit" \
      --prompt-variant "$prompt_variant" \
      --repair-mode no_repair \
      --conversation-mode stateless \
      --model "$model" \
      --max-tokens "$max_tokens" \
      --llm-timeout 300 \
      --test-timeout 10 \
      --eval-workers 16 \
      2>&1 | tee "$log_path"
  fi
  status=${PIPESTATUS[0]}
  if [[ "$status" -ne 0 ]]; then
    echo "FAILED: model=$model variant=$prompt_variant guidance=${guidance:-none} status=$status"
    return "$status"
  fi
  return 0
}

failures=0
for model in "${models[@]}"; do
  for variant in "${prompt_variants[@]}"; do
    run_variant "$model" "$variant" || failures=$((failures + 1))
  done
  for variant in "${paper_variants[@]}"; do
    run_variant "$model" "$variant" || failures=$((failures + 1))
  done
  for guidance in "${guidance_variants[@]}"; do
    run_variant "$model" patchpylot "$guidance" || failures=$((failures + 1))
  done
done

echo
total_runs=$(( ${#models[@]} * 8 ))
echo "Smoke matrix complete: $(( total_runs - failures ))/$total_runs runs completed"
if [[ "$failures" -ne 0 ]]; then
  echo "Failed or skipped runs: $failures" >&2
  exit 1
fi
