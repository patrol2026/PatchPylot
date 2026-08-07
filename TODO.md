# TODO

- Make few-shot prompting configurable: support selecting the reference dataset
  and the number of examples from the CLI or configuration. Keep the current
  fixed two-example setup until the prompt/evaluation protocol is finalized.
- Add an LLM guidance agent before the PatchPylot repair loop. The guidance
  agent should summarize deduplicated failures into a generic repair strategy,
  with the goal of reducing the number of repair iterations.
- Measure guidance-agent iteration reduction against the current deterministic
  feedback loop while keeping zero-shot, few-shot, and CoT baselines unchanged.
- Add agent memory after guidance is validated: store successful generic repair
  strategies, filter out test-specific details, and reuse strategies on future
  tasks without leaking assertions or canonical solutions.
