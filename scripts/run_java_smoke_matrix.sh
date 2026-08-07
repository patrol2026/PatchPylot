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
dataset="${PATCHPYLOT_JAVA_DATASET:-data/humanevalpack-java-test.jsonl}"
root="results/java/smoke-matrix"
failures=0

for model in "${models[@]}"; do
  model_slug="${model//:/-}"
  if ! ollama show "$model" >/dev/null 2>&1; then
    echo "SKIP model=$model (not available)"
    failures=$((failures + 1))
    continue
  fi
  for variant in "${variants[@]}"; do
    guidance=""
    attempts=1
    prompt_variant="$variant"
    if [[ "$variant" == "raw" || "$variant" == "heuristics" || "$variant" == "llm" ]]; then
      prompt_variant="zero-shot"
      guidance="$variant"
      attempts=2
    fi
    output="$root/$model_slug/$variant"
    guidance_args=()
    if [[ -n "$guidance" ]]; then
      guidance_args=(--repair-guidance "$guidance")
    fi
    echo "===== model=$model variant=$variant ====="
    if ! uv run python scripts/run_humaneval.py \
      --language java \
      --dataset "$dataset" \
      --model "$model" \
      --prompt-variant "$prompt_variant" \
      --few-shot-count 2 \
      --repair-attempts "$attempts" \
      --guidance-model "$model" \
      --guidance-max-tokens 256 \
      --limit 1 \
      --max-tokens 1024 \
      --llm-timeout 300 \
      --output "$output" "${guidance_args[@]}"; then
      failures=$((failures + 1))
    fi
  done
done

echo "Java smoke matrix complete; failures=$failures"
exit "$failures"
