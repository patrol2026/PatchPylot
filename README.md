# PatchPylot

PatchPylot is an agent-based automated program repair (APR) framework for
evaluating LLM-driven bug fixing on the HumanEvalPack benchmark. It combines a
repair agent with an optional guidance agent in a bounded feedback loop, and
compares this against standard prompting baselines (zero-shot, few-shot, and
chain-of-thought) across Python, Java, and JavaScript.

## Key features

- **Bounded repair loop** — failed repairs are retried with execution
  diagnostics fed back to the model (configurable attempt limit).
- **Guidance ablation** — three feedback modes: `raw` assertion diagnostics,
  deterministic `heuristics` deduplication, or a separate guidance `llm` that
  summarizes failures into a generic repair strategy.
- **Leakage-controlled few-shot** — the two canonical example tasks are held
  out of the evaluation set so prompts cannot leak into scoring.
- **Multi-language** — Python, Java, and JavaScript share one architecture:
  Tree-sitter AST sanitization, isolated compilation/execution, and structured
  assertion-failure metadata.
- **Rich metrics** — pass@1, average pass rate, per-iteration best-so-far
  quality, and repair/guidance token and latency accounting for
  quality-versus-cost analysis.

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) with the models you want to evaluate
  (e.g. `ollama pull llama3:8b`)
- For Java evaluation: a JDK (`javac`/`java` on `PATH`)
- For JavaScript evaluation: Node.js (`node` on `PATH`)

Other providers (OpenAI-compatible, OpenRouter, Anthropic) are supported via
environment variables; see [Configuration](#configuration).

## Installation

```bash
git clone <this-repository>
cd patchpylot
uv sync
```

## Prepare the benchmark data

Download BigCode's HumanEvalPack and create the leakage-controlled splits:

```bash
# Downloads one JSONL per language into data/
uv run python scripts/download_humanevalpack.py

# Holds out Python/0 and Python/2 as canonical examples,
# leaving 162 evaluation tasks
uv run python scripts/create_python_examples_split.py
```

This produces:

```text
data/sampled/examples/humanevalpack-python.jsonl       # 2 reference tasks
data/sampled/humaneval_eval/humanevalpack-python.jsonl # 162 evaluation tasks
```

For Java and JavaScript, the analogous held-out examples are `Java/0`,
`Java/2`, `JavaScript/0`, and `JavaScript/2`.

## Running an evaluation

The unified entry point selects the language and forwards all other flags to
the language-specific runner:

```bash
uv run python scripts/run_humaneval.py \
  --language python \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --prompt-variant zero-shot \
  --model llama3:8b \
  --max-tokens 1024 \
  --llm-timeout 300 \
  --test-timeout 10
```

`--language` accepts `python` (default), `java`, or `javascript`.

### Prompt variants

All variants use the same benchmark tasks and differ only in prompting.
Select one with `--prompt-variant`:

| Variant | Description |
|---|---|
| `zero-shot` | Task context and buggy body only (default). |
| `few-shot` | Adds the two held-out solved reference conversations. |
| `cot` | Few-shot examples with concrete rationales; the model reasons internally. One-shot, no repair loop. |
| `patchpylot` | Full repair loop with diagnostics feedback and bounded retries. |

Example PatchPylot run:

```bash
uv run python scripts/run_humaneval.py \
  --language python \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --prompt-variant patchpylot \
  --repair-guidance heuristics \
  --repair-attempts 3 \
  --model llama3:8b \
  --max-tokens 1024 \
  --llm-timeout 300 \
  --test-timeout 10
```

Cases are evaluated independently; one failure does not stop the run.
Assertions execute in isolated subprocesses with bounded parallelism
(`--eval-workers`, 4 by default); `--test-timeout` applies per assertion.

### Guidance ablation

Keep every other setting fixed and vary only `--repair-guidance`:

```bash
--repair-guidance raw          # raw assertion diagnostics, no guidance agent
--repair-guidance heuristics   # deterministic dedup/normalization, no guidance agent
--repair-guidance llm          # separate guidance LLM (default); optionally:
    --guidance-model llama3:8b \
    --guidance-max-tokens 512
```

The one-shot (no-loop) baseline is selected with `--repair-mode no_repair`;
its results are stored separately and must not be compared against the
repair-loop ablations as a guidance condition.

Repair conversations keep message history by default; pass
`--conversation-mode stateless` for an explicit no-memory ablation.

### Batch matrices

Shell wrappers run the full model × variant matrices:

```bash
./scripts/run_smoke_matrix.sh                       # Python, 5-task smoke run
PATCHPYLOT_SMOKE_LIMIT=162 ./scripts/run_smoke_matrix.sh  # full Python matrix
./scripts/run_java_matrix.sh                        # full Java matrix
./scripts/run_javascript_matrix.sh                  # full JavaScript matrix
./scripts/run_java_then_javascript_matrix.sh        # both, sequentially
```

## Inspecting prompts

Render the exact prompt for any task and variant without calling a model:

```bash
uv run python scripts/render_humaneval_prompt.py \
  --dataset data/sampled/humaneval_eval/humanevalpack-python.jsonl \
  --task-id Python/17 \
  --prompt-variant patchpylot \
  --output rendered_prompts/Python-17-patchpylot.txt
```

Sample renders for `Python/17` are included under `rendered_prompts/`.

## Outputs

Each run writes to:

```text
results/<model>/<prompt_type>/<timestamp>/
├── <dataset>_<model>_<timestamp>.jsonl        # per-case results
├── summary_<dataset>_<model>_<timestamp>.json # aggregate metrics
└── evaluation_report_<dataset>_<model>_<timestamp>.txt
```

PatchPylot runs nest the guidance mode:
`results/<model>/patchpylot/repair/{raw,heuristics,llm}/<timestamp>/` and
`results/<model>/patchpylot/no_repair/<timestamp>/` for the one-shot baseline.

Per-case JSONL rows retain raw responses, sanitized repairs, per-assertion
results, token metrics, and timing. The summary JSON includes
`iteration_metrics` — best-so-far average pass rate and pass@1 after each
repair iteration plus cumulative repair/guidance time and token usage — for
plotting quality-versus-cost curves.

Aggregate results across languages with:

```bash
uv run python scripts/summarize_language_results.py
```

## Configuration

The LLM client reads configuration from environment variables (a local `.env`
file is supported and gitignored):

| Variable | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | `ollama`, `openai`, `openrouter`, `anthropic`, … | `ollama` |
| `LLM_MODEL` / `<PROVIDER>_MODEL` | Default model name | provider-specific |
| `OLLAMA_BASE_URL` | Ollama endpoint | `http://localhost:11434` |
| `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL` | OpenRouter access | — |
| `LLM_MAX_OUTPUT_TOKENS` | Output token cap | `12288` |

CLI flags (`--model`, `--max-tokens`, …) override environment values.

## Repository layout

```text
scripts/                       # Runners, matrices, data preparation
src/patchpylot/
├── agents/repair/             # Repair agent + Jinja prompt templates (per language)
├── agents/guidance/           # Guidance agent + prompt templates
├── eval/                      # Assertion-level evaluator
├── llm/                       # Provider-agnostic LangChain client + metrics
└── utils/                     # Logging, prompt rendering, AST sanitization
analysis/errors.ipynb          # CoT vs PatchPylot failure-overlap analysis
rendered_prompts/              # Prompt snapshots for human review
data/                          # Benchmark JSONL (generated, gitignored)
results/                       # Run outputs (generated, gitignored)
```

Additional documentation:

- [run.md](run.md) — the full benchmark run matrix and per-language status
- [challenges.md](challenges.md) — evaluation-design decisions and their rationale

## Citation

If you use PatchPylot in your research, please cite the accompanying paper:

```bibtex
@misc{patchpylot,
  title  = {PatchPylot},
  author = {[Author list]},
  year   = {2026},
  note   = {Citation to be updated upon publication}
}
```
