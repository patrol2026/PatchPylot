#!/usr/bin/env python3
"""Render one HumanEvalPack repair prompt for human inspection."""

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


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return f"<external>/{path.name}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/sampled/dev/humanevalpack-python.jsonl",
    )
    parser.add_argument("--task-id", default="Python/0")
    parser.add_argument(
        "--prompt-variant",
        default="zero-shot",
        choices=(
            "zero-shot",
            "few-shot",
            "cot",
            "patchpylot",
            "self-repair",
            "mu-fix",
        ),
    )
    parser.add_argument("--model", default="llama3:8b")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file; defaults to rendered_prompts/<task-id>.txt",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(read_jsonl(args.dataset))
    few_shot_rows = list(read_jsonl(FEW_SHOT_DATASET))
    row = next(
        (candidate for candidate in rows if candidate.get("task_id") == args.task_id),
        None,
    )
    if row is None:
        raise SystemExit(f"Task {args.task_id!r} was not found in {args.dataset}")

    system_prompt = render_prompt(
        "repair/prompts/system_prompt.j2",
        few_shot_examples=format_few_shot_examples(
            few_shot_rows,
            FEW_SHOT_COUNT,
            include_rationale=args.prompt_variant in {"cot", "patchpylot"},
        ),
        prompt_variant=args.prompt_variant,
    )
    user_prompt = render_prompt(
        "repair/prompts/user_prompt.j2",
        buggy=row["buggy_solution"],
        prompt=row.get("prompt", ""),
        declaration=row.get("declaration", ""),
        entry_point=row.get("entry_point", ""),
        few_shot_examples=format_few_shot_examples(
            few_shot_rows,
            FEW_SHOT_COUNT,
            include_rationale=args.prompt_variant in {"cot", "patchpylot"},
        ),
        prompt_variant=args.prompt_variant,
    )

    output = args.output or (
        ROOT / "rendered_prompts" / f"{slug(args.task_id)}.txt"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(
            (
                f"MODEL: {args.model}",
                f"DATASET: {display_path(args.dataset)}",
                f"TASK ID: {args.task_id}",
                f"ENTRY POINT: {row.get('entry_point', '')}",
                f"PROMPT VARIANT: {args.prompt_variant}",
                "",
                "===== SYSTEM PROMPT =====",
                system_prompt,
                "",
                "===== USER PROMPT =====",
                user_prompt,
                "",
            )
        ),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
