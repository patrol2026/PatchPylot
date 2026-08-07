#!/usr/bin/env bash

set -uo pipefail

models=(
  "llama3:8b"
  "qwen2.5-coder:latest"
  "phi4:latest"
  "gemma3:27b"
  "qwen3:8b"
)
variants=("zero-shot" "few-shot" "cot" "raw" "heuristics" "llm")
dataset="${PATCHPYLOT_JS_DATASET:-data/humanevalpack-js-test.jsonl}"
limit="${PATCHPYLOT_JS_LIMIT:-162}"
root="results/js/full-matrix"
failures=0

for model in "${models[@]}"; do
  model_slug="${model//:/-}"
  if ! ollama show "$model" >/dev/null 2>&1; then
    echo "SKIP model=$model (not available)"
    failures=$((failures + 1))
    continue
  fi
  for variant in "${variants[@]}"; do
    prompt_variant="$variant"
    attempts=1
    guidance_args=()
    if [[ "$variant" == "raw" || "$variant" == "heuristics" || "$variant" == "llm" ]]; then
      prompt_variant="zero-shot"
      attempts=10
      guidance_args=(--repair-guidance "$variant")
    fi
    output="$root/$model_slug/$variant"
    echo "===== model=$model variant=$variant limit=$limit ====="
    if ! uv run python scripts/run_humaneval.py \
      --language javascript \
      --dataset "$dataset" \
      --model "$model" \
      --prompt-variant "$prompt_variant" \
      --few-shot-count 2 \
      --repair-attempts "$attempts" \
      --guidance-model "$model" \
      --guidance-max-tokens 512 \
      --limit "$limit" \
      --max-tokens 1024 \
      --llm-timeout 300 \
      --output "$output" "${guidance_args[@]}"; then
      failures=$((failures + 1))
    fi
  done
done

echo "JavaScript full matrix complete; failures=$failures"
exit "$failures"
