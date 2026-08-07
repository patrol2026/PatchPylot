#!/usr/bin/env python3
"""Render one PatchPylot repair-revision prompt for human inspection."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEW_SHOT_DATASET = ROOT / "data/sampled/examples/humanevalpack-python.jsonl"
sys.path.insert(0, str(ROOT / "src"))

from patchpylot.utils.jsonl_io import read_jsonl  # noqa: E402
from patchpylot.utils.prompt_renderer import (  # noqa: E402
    FEW_SHOT_COUNT,
    format_few_shot_examples,
    render_prompt,
)


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/sampled/humaneval_eval/humanevalpack-python.jsonl",
    )
    parser.add_argument("--task-id", default="Python/17")
    parser.add_argument("--model", default="llama3:8b")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file; defaults to rendered_prompts/<task-id>-repair.txt",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row = next(
        (candidate for candidate in read_jsonl(args.dataset)
         if candidate.get("task_id") == args.task_id),
        None,
    )
    if row is None:
        raise SystemExit(f"Task {args.task_id!r} was not found in {args.dataset}")

    examples = list(read_jsonl(FEW_SHOT_DATASET))
    few_shot_examples = format_few_shot_examples(
        examples,
        FEW_SHOT_COUNT,
        include_rationale=True,
    )
    system_prompt = render_prompt(
        "repair/prompts/system_prompt.j2",
        few_shot_examples=few_shot_examples,
        prompt_variant="patchpylot",
    )
    feedback = (
        "Overall result: 1/5 tests passed (20.00%).\n"
        "Assertion 1 failed: NameError: name 'note_map' is not defined\n"
        "Assertion 2 failed: NameError: name 'note_map' is not defined\n"
        "Assertion 3 failed: NameError: name 'note_map' is not defined\n"
        "Assertion 4 failed: NameError: name 'note_map' is not defined"
    )
    user_prompt = render_prompt(
        "repair/prompts/repair_prompt.j2",
        current_code=row["buggy_solution"],
        prompt=row.get("prompt", ""),
        feedback=feedback,
        prompt_variant="patchpylot",
    )

    output = args.output or (ROOT / "rendered_prompts" / f"{slug(args.task_id)}-repair.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(
            (
                f"MODEL: {args.model}",
                f"TASK ID: {args.task_id}",
                "PROMPT VARIANT: patchpylot revision",
                "",
                "===== SYSTEM MESSAGE =====",
                system_prompt,
                "",
                "===== USER MESSAGE =====",
                user_prompt,
                "",
            )
        ),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
