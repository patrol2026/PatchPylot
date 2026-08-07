#!/usr/bin/env python3
"""Move the first reference tasks from the dev file into examples/."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patchpylot.utils.jsonl_io import read_jsonl, write_jsonl  # noqa: E402


def main() -> None:
    dev_path = ROOT / "data/sampled/dev/humanevalpack-python.jsonl"
    eval_path = ROOT / "data/sampled/eval/humanevalpack-python.jsonl"
    examples_path = ROOT / "data/sampled/examples/humanevalpack-python.jsonl"
    evaluation_path = ROOT / "data/sampled/humaneval_eval/humanevalpack-python.jsonl"
    rows = list(read_jsonl(dev_path))
    if examples_path.exists():
        examples = list(read_jsonl(examples_path))
        if {row.get("task_id") for row in examples} != {"Python/0", "Python/2"}:
            raise SystemExit(f"Unexpected example tasks in {examples_path}")
        remaining = rows
    else:
        examples = [
            row for row in rows if row.get("task_id") in {"Python/0", "Python/2"}
        ]
        if len(examples) != 2:
            raise SystemExit("Expected Python/0 and Python/2 in the dev dataset")
        remaining = [row for row in rows if row not in examples]

    write_jsonl(examples, examples_path)
    write_jsonl(remaining, dev_path)
    eval_rows = list(read_jsonl(eval_path))
    benchmark_rows = remaining + eval_rows
    benchmark_rows.sort(key=lambda row: int(str(row["task_id"]).rsplit("/", 1)[-1]))
    write_jsonl(benchmark_rows, evaluation_path)
    print(f"Examples: {examples_path} ({len(examples)} rows)")
    print(f"Dev: {dev_path} ({len(remaining)} rows)")
    print(f"HumanEval evaluation set: {evaluation_path} ({len(benchmark_rows)} rows)")


if __name__ == "__main__":
    main()
