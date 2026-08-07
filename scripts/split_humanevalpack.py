#!/usr/bin/env python3
"""Create a reproducible dev/eval split from HumanEvalPack JSONL files."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_INPUT_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("data/sampled")
DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for row in rows:
            json.dump(row, output_file, ensure_ascii=False, separators=(",", ":"))
            output_file.write("\n")


def task_key(task_id: str) -> str:
    """Return the language-independent HumanEval task index."""
    return task_id.rsplit("/", maxsplit=1)[-1]


def main() -> None:
    args = parse_args()
    if not 0 < args.dev_ratio < 1:
        raise ValueError("--dev-ratio must be between 0 and 1")

    files = sorted(args.input_dir.glob("humanevalpack-*-test.jsonl"))
    if not files:
        raise FileNotFoundError(f"No HumanEvalPack JSONL files found in {args.input_dir}")

    rows_by_config = {path.stem.removeprefix("humanevalpack-").removesuffix("-test"): read_jsonl(path) for path in files}
    task_keys_by_config = {
        config: {task_key(row["task_id"]) for row in rows}
        for config, rows in rows_by_config.items()
    }
    first_task_keys = next(iter(task_keys_by_config.values()))
    if any(task_keys != first_task_keys for task_keys in task_keys_by_config.values()):
        raise ValueError("Configs do not contain identical task indices; refusing to create an inconsistent split")

    task_keys = sorted(first_task_keys, key=int)
    random.Random(args.seed).shuffle(task_keys)
    dev_count = round(len(task_keys) * args.dev_ratio)
    split_keys = {"dev": set(task_keys[:dev_count]), "eval": set(task_keys[dev_count:])}

    for split_name, selected_keys in split_keys.items():
        split_dir = args.output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for config, rows in rows_by_config.items():
            selected_rows = [row for row in rows if task_key(row["task_id"]) in selected_keys]
            selected_rows.sort(key=lambda row: int(task_key(row["task_id"])))
            write_jsonl(selected_rows, split_dir / f"humanevalpack-{config}.jsonl")

    manifest = {
        "dataset": "bigcode/humanevalpack",
        "seed": args.seed,
        "dev_ratio": args.dev_ratio,
        "counts": {split: len(keys) for split, keys in split_keys.items()},
        "dev_task_indices": sorted(split_keys["dev"], key=int),
        "eval_task_indices": sorted(split_keys["eval"], key=int),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Created {manifest['counts']['dev']} dev and {manifest['counts']['eval']} eval tasks")


if __name__ == "__main__":
    main()
