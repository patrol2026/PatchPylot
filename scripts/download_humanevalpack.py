#!/usr/bin/env python3
"""Download BigCode's HumanEvalPack dataset as one JSONL file per config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset


DATASET_ID = "bigcode/humanevalpack"
DEFAULT_SPLIT = "test"
DEFAULT_OUTPUT_DIR = Path("data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for JSONL files (default: data).",
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        help="Dataset split to download (default: test).",
    )
    parser.add_argument(
        "--config",
        dest="configs",
        action="append",
        help="Config/language to download; repeat for multiple configs. Defaults to all configs.",
    )
    return parser.parse_args()


def write_jsonl(dataset, output_path: Path) -> int:
    """Write dataset rows as UTF-8 JSON Lines and return the row count."""
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    row_count = 0
    with temporary_path.open("w", encoding="utf-8") as output_file:
        for row in dataset:
            json.dump(row, output_file, ensure_ascii=False, separators=(",", ":"))
            output_file.write("\n")
            row_count += 1
    temporary_path.replace(output_path)
    return row_count


def main() -> None:
    args = parse_args()
    configs = args.configs or get_dataset_config_names(DATASET_ID)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for config in configs:
        print(f"Loading {DATASET_ID}/{config} [{args.split}] ...")
        dataset = load_dataset(DATASET_ID, name=config, split=args.split)
        output_path = args.output_dir / f"humanevalpack-{config}-{args.split}.jsonl"
        row_count = write_jsonl(dataset, output_path)
        print(f"Wrote {row_count} rows to {output_path}")


if __name__ == "__main__":
    main()
