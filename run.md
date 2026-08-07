# Benchmark Run Matrix

Status recorded from result summaries and completed run logs. `Done` means a
completed result exists. `Pending` means no completed result is present.

The matrix variants are the eight runs defined by `scripts/run_smoke_matrix.sh`:

1. zero-shot
2. few-shot
3. CoT
4. self-repair
5. MuFix
6. PatchPylot/raw
7. PatchPylot/heuristics
8. PatchPylot/LLM guidance

| Model | Zero-shot | Few-shot | CoT | Self-repair | MuFix | PatchPylot/raw | PatchPylot/heuristics | PatchPylot/LLM | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `llama3:8b` | Done | Done | Done | Pending | Pending | Done | Done | Done | Partial |
| `qwen3:8b` | Done | Done | Done | Done | Done | Done | Done | Done | Done |
| `qwen2.5-coder:latest` | Done | Done | Done | Pending | Pending | Done | Done | Done | Partial |
| `phi4:latest` | Done | Done | Done | Pending | Pending | Done | Done | Done | Partial |
| `gemma3:27b` | Done | Done | Done | Pending | Pending | Pending | Pending | Pending | In progress |
| `gpt-oss:latest` | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| `gemma4:31b` | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

## Java matrix

Java runs use `data/humanevalpack-java-test.jsonl` and the language-specific
prompts. The existing trial was only a five-task smoke run, so it is tracked
separately from the full matrix above.

Java few-shot and CoT use the two canonical Java examples `Java/0` and
`Java/2`, held out from evaluation.

Java now follows the shared repair architecture: Tree-sitter AST extraction for
sanitization, compiler-backed isolated execution, and bounded revisions through
`--repair-attempts`.

Java execution feedback also reports failed assertion indices and their source
lines in structured metadata. Guidance receives that metadata plus the
mode-specific diagnostic, without receiving the complete test source.

The Java guidance ablation is also available:

```bash
uv run python scripts/run_humaneval.py --language java \
  --model llama3:8b \
  --dataset data/humanevalpack-java-test.jsonl \
  --prompt-variant zero-shot \
  --repair-attempts 3 \
  --repair-guidance raw       # or heuristics, or llm
```

For `llm`, optionally set `--guidance-model` and `--guidance-max-tokens`.

The Java few-shot command is:

```bash
uv run python scripts/run_humaneval.py \
  --language java \
  --dataset data/humanevalpack-java-test.jsonl \
  --model llama3:8b \
  --prompt-variant few-shot \
  --few-shot-count 2 \
  --limit 5
```

| Language / Model | Zero-shot | Few-shot | CoT | Self-repair | MuFix | PatchPylot/raw | PatchPylot/heuristics | PatchPylot/LLM | Overall |
|---|---|---|---|---|---|---|---|---|---|
| Java / `llama3:8b` | Smoke 3/5 | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

## Current run

The active Gemma run is processing the CoT variant. Its configuration is:

```text
dataset:          data/sampled/humaneval_eval/humanevalpack-python.jsonl
model:            gemma3:27b
max_tokens:       1024
llm_timeout:      300s
test_timeout:     10s
eval_workers:     16
repair_mode:      no_repair
conversation:     stateless
limit:            all
```

After CoT completes, the remaining Gemma variants are self-repair, MuFix, and
the three PatchPylot guidance modes.

## Run command

The matrix runner is:

```bash
./scripts/run_smoke_matrix.sh
```

For a full 162-task run, use:

```bash
PATCHPYLOT_SMOKE_LIMIT=162 ./scripts/run_smoke_matrix.sh
```

The script defaults to five tasks unless `PATCHPYLOT_SMOKE_LIMIT` is set.

## Java trial

Java uses language-specific prompts and a `javac`/`java` evaluator. The first
five-task `llama3:8b` trial can be run with:

```bash
uv run python scripts/run_humaneval_java.py \
  --dataset data/humanevalpack-java-test.jsonl \
  --model llama3:8b \
  --limit 5 \
  --max-tokens 1024 \
  --llm-timeout 300
```

Results are written to `results/llama3-8b/java/java-baseline.jsonl`.

Latest smoke result: **3/5 passed**. `Java/2`, `Java/3`, and `Java/4` passed;
`Java/0` and `Java/1` compiled and ran but failed behavioral assertions.

A two-task revision smoke test completed with `1/2` passed. `Java/0` passed on
the first attempt; `Java/1` used both attempts and remained failing.

The three guidance modes were each smoke-tested on two Java tasks with two
repair attempts. All three modes completed successfully; those smoke trials
reported `0/2` because the sampled candidates remained behaviorally incorrect.

Latest one-case smoke matrix with `llama3:8b`:

| Variant | Case | Result |
|---|---|---|
| Zero-shot | `Java/0` | 0/1 |
| Few-shot | `Java/1` | 0/1 |
| CoT | `Java/1` | 0/1 |
| Raw guidance | `Java/0`, 2 attempts | 1/1 |
| Heuristic guidance | `Java/0`, 2 attempts | 1/1 |
| LLM guidance | `Java/0`, 2 attempts | 1/1 |

The four-model Java smoke matrix is run with:

```bash
./scripts/run_java_smoke_matrix.sh
```

The full 162-task Java matrix is run with:

```bash
./scripts/run_java_matrix.sh
```

It writes to `results/java/full-matrix/` and runs all four models across all
six variants. `Java/0` and `Java/2` are held out as the two shared examples.

## JavaScript

JavaScript now uses the same architecture through `--language javascript`:
Tree-sitter AST sanitization, Node execution, structured `console.assert`
failure metadata, bounded repair revisions, and raw/heuristic/LLM guidance.
The shared JavaScript examples are `JavaScript/0` and `JavaScript/2`.

Validated one-case trial:

```bash
uv run python scripts/run_humaneval.py \
  --language javascript \
  --model llama3:8b \
  --dataset data/humanevalpack-js-test.jsonl \
  --limit 1
```

Result: `JavaScript/1` passed. Output is under
`results/llama3-8b/javascript/ast-smoke/`.

The 24-run JavaScript smoke matrix is run with:

```bash
bash scripts/run_javascript_smoke_matrix.sh
```

It writes one case per variant under `results/js/smoke/`.

Latest JavaScript smoke result before adding `llama3:8b`:

| Model | Six variants |
|---|---:|
| `qwen2.5-coder:latest` | 6/6 |
| `phi4:latest` | 6/6 |
| `gemma3:27b` | 6/6 |
| `qwen3:8b` | 6/6 |

With `llama3:8b` included, the Java and JavaScript matrices each contain 30
runs: five models across six variants.

The JavaScript `llama3:8b` smoke extension completed `6/6`; its outputs are in
`results/js/smoke/llama3-8b/`.

## Sequential Java then JavaScript matrices

The full JavaScript matrix writes to `results/js/full-matrix/`. To run the
full Java matrix followed by the full JavaScript matrix in one sequential job:

```bash
bash scripts/run_java_then_javascript_matrix.sh
```

Java writes to `results/java/full-matrix/`; JavaScript starts only after the
Java runner exits.

Latest four-model Java smoke results, one case per variant. Outputs are stored
under `results/java/smoke-matrix/`.

| Model | Zero-shot | Few-shot | CoT | Raw | Heuristics | LLM guidance | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5-coder:latest` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 6/6 |
| `phi4:latest` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 6/6 |
| `gemma3:27b` | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 6/6 |
| `qwen3:8b` | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/6 |

The unified CLI now selects the language explicitly:

```bash
uv run python scripts/run_humaneval.py --language java \
  --model llama3:8b \
  --dataset data/humanevalpack-java-test.jsonl \
  --limit 5
```
