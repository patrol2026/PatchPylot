from __future__ import annotations

from difflib import ndiff
from pathlib import Path
from typing import Any, Sequence

from jinja2 import Environment, FileSystemLoader, StrictUndefined

PROMPT_ROOT = Path(__file__).resolve().parents[1] / "agents"
FEW_SHOT_COUNT = 2


_env = Environment(
    loader=FileSystemLoader(str(PROMPT_ROOT)),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


# todo: change here
_PROMPT_VARIANT_ALIASES = {
    "zero-shot": "zero_shot",
    "zero_shot": "zero_shot",
    "zeroshot": "zero_shot",
    "stripped": "zero_shot",
    "few-shot": "few_shot",
    "few_shot": "few_shot",
    "fewshot": "few_shot",
    "cot": "cot",
    "patchpylot": "patchpylot",
    "contract": "patchpylot",
    "self-repair": "self_repair",
    "self_repair": "self_repair",
    "mufix": "mu_fix",
    "mu-fix": "mu_fix",
    "mu_fix": "mu_fix",
}


def normalize_prompt_variant(variant: str | None) -> str:
    """Normalize prompt-ablation variant names used by the batch runner."""
    key = (variant or "contract").strip().lower().replace(" ", "_")
    try:
        return _PROMPT_VARIANT_ALIASES[key]
    except KeyError as exc:
        valid = ", ".join(sorted(_PROMPT_VARIANT_ALIASES))
        raise ValueError(
            f"Unknown prompt variant {variant!r}. Valid aliases: {valid}"
        ) from exc


def prompt_variant_flags(variant: str | None) -> dict[str, bool]:
    """Return Jinja switches for prompting-technique ablations.

    Variants:
    - zero_shot: problem context only.
    - few_shot: problem context plus reference repair examples.
    - patchpylot: problem context plus defect hints.
    - self_repair: problem context for feedback-driven repair.
    - mu_fix: problem context for test-example understanding refinement.
    """
    normalized = normalize_prompt_variant(variant)
    return {
        "include_examples": normalized in {
            "few_shot", "cot", "patchpylot", "mu_fix"
        },
        "include_reasoning": normalized in {"cot", "patchpylot", "mu_fix"},
        "include_patchpylot_strategy": normalized == "patchpylot",
    }


def format_few_shot_examples(
    rows: Sequence[dict[str, Any]],
    limit: int = FEW_SHOT_COUNT,
    include_rationale: bool = False,
) -> str:
    """Format solved reference repairs for the few-shot prompt variant."""
    examples = [row for row in rows if row.get("canonical_solution")][:limit]
    if not examples:
        return "(No solved reference examples available.)"

    sections = []
    for index, row in enumerate(examples, start=1):
        rationale = []
        if include_rationale:
            bug_type = row.get("bug_type") or "logic"
            symptoms = row.get("failure_symptoms") or "incorrect behavior"
            article = "an" if str(bug_type)[0].lower() in "aeiou" else "a"
            differences = list(
                ndiff(
                    str(row.get("buggy_solution", "")).splitlines(),
                    str(row.get("canonical_solution", "")).splitlines(),
                )
            )
            removed = [line[2:].strip() for line in differences if line.startswith("- ")]
            added = [line[2:].strip() for line in differences if line.startswith("+ ")]
            if len(removed) == 1 and len(added) == 1:
                change = f"changed `{removed[0]}` to `{added[0]}`"
            else:
                change = (
                    f"replaced {len(removed)} buggy line(s) with "
                    f"{len(added)} corrected line(s)"
                )
            rationale = [
                "",
                f"Rationale: The fix {change} to address {article} "
                f"{bug_type} defect causing {symptoms}.",
            ]
        section = [
            f"### Example {index} ({row.get('task_id', 'unknown')})",
            "",
            "#### User message",
            "Problem:",
            str(row.get("prompt") or row.get("instruction") or ""),
            "",
            "Buggy function body:",
            "```python",
            str(row.get("buggy_solution", "")),
            "```",
            "",
            "#### Assistant message",
            *rationale,
            "",
            "Corrected complete function:",
            "```python",
            "".join(
                [
                    str(row.get("declaration", "")),
                    str(row.get("canonical_solution", "")),
                ]
            ),
            "```",
        ]
        sections.append("\n".join(section))
    return "\n\n".join(sections)


def render_prompt(template_name: str, **context: Any) -> str:
    variant = normalize_prompt_variant(context.get("prompt_variant"))
    defaults: dict[str, Any] = {
        "prompt_variant": variant,
        **prompt_variant_flags(variant),
    }
    defaults.update(context)
    template = _env.get_template(template_name)
    return template.render(**defaults).strip()
