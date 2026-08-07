# Repair Challenges and Resolutions

This document records issues that affect the reliability or interpretation of
the PatchPylot evaluation.

## 1. Repair versus no-repair comparison

The historical one-shot run was initially mixed with repair-loop results. That
made it unclear whether a difference came from guidance or from allowing more
repair attempts.

Resolution:

- `--repair-mode no_repair` is the one-shot baseline.
- `--repair-mode repair` enables the bounded repair loop.
- Repair-loop runs are stored below `results/<model>/patchpylot/repair/`.
- No-repair runs are stored below `results/<model>/patchpylot/no_repair/`.

For a fair comparison, iteration 1 of a repair run can also serve as the
no-repair measurement when the prompt and model configuration are identical.

## 2. Guidance ablation and overfitting

The guidance study has three conditions:

- `raw`: all failed assertion diagnostics are sent to the repair model.
- `heuristics`: deterministic diagnostic normalization and deduplication are
  used, without a guidance LLM.
- `llm`: heuristic diagnostics are first analyzed by a separate guidance LLM,
  then the strategy is sent to the repair model.

The guidance agent must not receive benchmark bug labels or hidden metadata. It
must infer the defect from the problem, candidate body, and diagnostics. The
heuristics and LLM conditions avoid assertion-specific inputs where possible;
the raw condition is intentionally the higher-overfitting baseline.

## 3. Raw diagnostics and shortcut repairs

Raw diagnostics can expose concrete inputs, expected outputs, assertion
expressions, and exact failing cases. A model may satisfy those cases directly
without inferring the general defect.

Therefore, a raw patch has two possible interpretations:

- **Benchmark success:** the patch passes all exposed benchmark assertions.
- **General repair success:** the patch also passes unseen or property-based
  checks and does not hardcode observed inputs or outputs.

Raw results should be reported as a high-information, higher-overfitting
upper-bound condition. Suspicious patches should be reviewed for copied
input/output pairs, assertion-specific branches, test-derived constants, or
unused general logic. Heuristic and LLM conditions provide stronger evidence of
defect understanding because they reduce exposure to concrete assertion data.

## 4. Stagnating revisions

A repair model can return the same function body after receiving new feedback.
Repeated code wastes iterations and can make the loop appear active without
making progress.

Resolution:

- The runner compares each revision with the candidate used for that revision.
- It logs a visible stagnation warning.
- Each attempt records `unchanged_from_previous`.
- The summary records `stagnation_events`.
- The next guidance request receives a warning to propose a materially
  different strategy.
- The guidance prompt explicitly requires a strategy change after stagnation.

The loop remains bounded; stagnation does not create an unbounded retry cycle.

## 5. Conversational repair memory

Revision calls need to know which candidate and strategy already failed. A
stateless call can receive the latest body but cannot naturally distinguish the
initial repair from later failed directions.

Resolution:

- The repair agent uses LangChain `HumanMessage` and `AIMessage` objects by
  default.
- Each task starts a fresh conversation.
- The sequence is user repair request, assistant patch, user revision request,
  assistant revised patch, and so on.
- A bounded textual summary of the last three attempts is also retained for
  explicit inspection and JSONL reproducibility.
- `--conversation-mode stateless` remains available as an ablation.

Historical raw and heuristic runs created before this feature are marked
`conversation_mode: stateless`.

## 6. Test-scope preservation

The first canonical-solution sweep reported six failures. Investigation showed
that the evaluator extracted assertions from helper functions and executed them
in a new wrapper, losing local variables such as loop-generated inputs.

Resolution:

- Assertion isolation now keeps each selected assertion inside the original
  test helper function.
- Non-selected assertions are replaced with `pass`.
- Assertions still run independently in bounded subprocesses and in parallel.

The corrected canonical sweep passes all 162 cases, covering 1,179 assertions,
with zero failures and zero timeouts.

## 7. Timeout and non-termination failures

Generated code can fail to advance a loop variable. For example, a parser may
handle note tokens but never advance past whitespace. This is a non-termination
bug, not merely a slow test.

Resolution:

- Each assertion runs in an isolated subprocess.
- The default test timeout is 10 seconds and can be overridden with
  `--test-timeout`.
- Guidance now distinguishes timeout/non-termination from assertion mismatch
  and is instructed to inspect progress and termination conditions.
- Runtime and temporary-directory paths are redacted from diagnostics.

Increasing the timeout can accommodate legitimate slow tests, but cannot fix an
infinite loop; it only delays detection.

## 8. Metrics needed for convergence analysis

Final pass@1 and APR do not show whether later repair iterations helped.

Resolution: new summary files include `iteration_metrics` with best-so-far
pass rate, pass@1, repair/guidance latency, and repair/guidance token usage.
These support quality-versus-iteration and quality-versus-cost plots.

## 9. Dataset leakage and split naming

The two solved examples are reserved for prompting and must not appear in the
evaluation set. The combined 162-task set was also temporarily named
`benchmark-2`, which obscured its purpose.

Resolution:

- Examples are `Python/0` and `Python/2` in `data/sampled/examples/`.
- `data/sampled/humaneval_eval/` contains the 162-task combined evaluation
  set and excludes both examples.
- The original 131-task split remains in `data/sampled/eval/`.

## 10. Reproducibility and anonymity

Absolute workstation paths appeared in summaries, rendered prompts, reports,
and timeout diagnostics.

Resolution:

- Project-internal paths are stored relative to the project root.
- External paths are represented as `<external>/<filename>`.
- Temporary execution paths are represented as `<temp>/case.py`.
- Logs include timestamps and are organized with the model and prompt mode.
