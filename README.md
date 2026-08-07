# PatchPylot

Agent-based Python automated program repair with LangChain and local Ollama models.

## Project layout

```text
data/
├── humanevalpack-python-test.jsonl       # Original 164-task source
└── sampled/
    ├── examples/                         # Two isolated canonical references
    ├── dev/                              # 31 non-reference tasks
    ├── eval/                             # 131 held-out tasks
    └── humaneval_eval/                   # 162 tasks: dev + eval, no examples

scripts/
├── run_humaneval_py.py                  # Main evaluation runner
├── render_humaneval_prompt.py           # Render one task for review
└── create_python_examples_split.py      # Create examples and humaneval_eval

src/patchpylot/
├── agents/repair/                        # Agent and Jinja prompt templates
├── eval/eval.py                          # Assertion-level evaluator
├── llm/                                  # Ollama/LangChain client
└── utils/                                # Logging, rendering, sanitization

rendered_prompts/                         # Human-review prompt snapshots
results/                                  # JSONL results and text reports
```

## Setup

```bash
ollama list
uv sync
```

## Prepare the 162-case benchmark

The canonical reference tasks `Python/0` and `Python/2` are kept outside the
benchmark so few-shot examples cannot leak into evaluation:

```bash
uv run python scripts/create_python_examples_split.py
```

This creates:

```text
data/sampled/examples/humanevalpack-python.jsonl       # 2 references
data/sampled/humaneval_eval/humanevalpack-python.jsonl # 162 evaluation tasks
```

## Run prompt variants

All variants use the same benchmark and differ only in prompting.

### Zero-shot

Task context and buggy body only. No solved examples, hints, or benchmark
metadata are provided.

```bash
uv run python scripts/run_humaneval_py.py \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --prompt-variant zero-shot \
  --model llama3:8b \
  --max-tokens 1024 \
  --llm-timeout 300 \
  --test-timeout 10
```

### Few-shot

Uses two solved reference conversations from the isolated examples file.

```bash
uv run python scripts/run_humaneval_py.py \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --prompt-variant few-shot \
  --model llama3:8b \
  --max-tokens 1024 \
  --llm-timeout 300 \
  --test-timeout 10
```

### PatchPylot

Uses the same isolated examples and asks the model to reason internally and
validate its repair. The target task receives no benchmark bug label or hint.
If a repair fails, PatchPylot feeds back diagnostics and retries up to 10 times
by default. The `heuristics` and `llm` modes remove assertion-specific inputs
before revision to reduce test-specific overfitting.

```bash
uv run python scripts/run_humaneval_py.py \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --prompt-variant patchpylot \
  --repair-guidance heuristics \
  --repair-attempts 3 \
  --model llama3:8b \
  --max-tokens 1024 \
  --llm-timeout 300 \
  --test-timeout 10
```

### Chain-of-thought with examples

The `cot` variant uses the two solved repair conversations with concrete
rationales and asks the model to reason internally. It remains one-shot and
does not activate the PatchPylot repair loop.

```bash
uv run python scripts/run_humaneval_py.py \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --prompt-variant cot \
  --model llama3:8b \
  --max-tokens 1024 \
  --llm-timeout 300 \
  --test-timeout 10
```

`zero-shot` is the default. Cases are evaluated independently; one failure
does not stop the benchmark.

For the PatchPylot ablation, keep every setting fixed and change only
`--repair-guidance`:

```bash
# Raw assertions; no guidance agent
--repair-guidance raw

# Heuristic diagnostic deduplication; no guidance agent
--repair-guidance heuristics

# Separate guidance LLM plus diagnostics
--repair-guidance llm \
--guidance-model llama3:8b \
--guidance-max-tokens 512
```

The default is `llm`. The summary JSON records the selected mode and model.

Repair conversations use LangChain messages by default: the initial user
request and assistant patch are followed by a revision user message containing
diagnostics and an assistant revision. Use `--conversation-mode stateless` for
an explicit no-memory ablation.

Assertions are evaluated in isolated subprocesses with bounded parallelism
(4 workers by default). Use `--eval-workers` to adjust concurrency; the
`--test-timeout` limit still applies independently to each assertion.

### Optional tmux and log capture

For a long run, start a tmux session and capture the terminal output with
`tee`:

```bash
tmux new -s patchpylot-few-shot
mkdir -p results
RUN_STAMP=$(date +%Y%m%d_%H%M%S)

set -o pipefail
uv run python scripts/run_humaneval_py.py \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --prompt-variant few-shot \
  --model llama3:8b \
  --max-tokens 1024 \
  --llm-timeout 300 \
  --test-timeout 10 \
  2>&1 | tee "results/llama3-8b/few_shot/humaneval_eval-few-shot_${RUN_STAMP}.log"
```

From another terminal, follow the log:

```bash
tail -f results/llama3-8b/few_shot/humaneval_eval-few-shot_<timestamp>.log
```

Detach with `Ctrl-b`, then `d`, and reattach later with:

```bash
tmux attach -t patchpylot-few-shot
```

## Render prompts for review

Render one task for any variant without running the model:

```bash
uv run python scripts/render_humaneval_prompt.py \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --task-id Python/17 \
  --prompt-variant patchpylot \
  --output rendered_prompts/Python-17-patchpylot.txt
```

## Outputs

Each run writes to:

```text
results/<model>/<prompt_type>/<timestamp>/
├── <dataset>_<model>_<timestamp>.jsonl
├── summary_<dataset>_<model>_<timestamp>.json
└── evaluation_report_<dataset>_<model>_<timestamp>.txt
```

PatchPylot adds the guidance ablation below its prompt-type directory:

```text
results/<model>/patchpylot/repair/raw/<timestamp>/
results/<model>/patchpylot/repair/heuristics/<timestamp>/
results/<model>/patchpylot/repair/llm/<timestamp>/
```

The one-shot baseline is kept separately as
`results/<model>/patchpylot/no_repair/<timestamp>/`; it must not be compared
with the repair-loop ablations as a guidance-only condition. Select it with
`--repair-mode no_repair`; the repair loop is the default.

The Rich summary displays cases, passed cases, pass ratio, pass@1, average
input/output tokens, average wall time, and output paths. The JSON summary
contains the aggregate run metrics. Per-case JSONL results retain raw
responses, sanitized repairs, per-assertion results, token metrics, and timing.
Summary JSON also contains `iteration_metrics`, with best-so-far APR and
pass@1 after each repair iteration, plus cumulative repair/guidance time and
repair/guidance token usage for plotting quality-versus-cost curves.

Few-shot and PatchPylot use the two fixed rows in the examples file. Prompt
snapshots are saved under `rendered_prompts/` only when explicitly requested by
`render_humaneval_prompt.py`.

uv run python scripts/summarize_language_results.py
