#!/usr/bin/env python3
"""Rebuild Java/JavaScript summary files from per-task JSONL records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def summarize(result_path: Path, expected_cases: int) -> Path:
    records = []
    with result_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {result_path}:{line_number}: {exc}") from exc

    passed = sum(bool(record.get("pass_at_1")) for record in records)
    errors = sum(1 for record in records if record.get("error"))
    attempts = [int(record.get("attempts_used") or 0) for record in records]
    language = "javascript" if result_path.name.startswith("javascript") else "java"
    model = records[0].get("model") if records else result_path.parent.parent.name
    summary = {
        "language": language,
        "model": model,
        "cases": len(records),
        "expected_cases": expected_cases,
        "complete": len(records) >= expected_cases,
        "passed_cases": passed,
        "failed_cases": len(records) - passed,
        "errors": errors,
        "pass_at_1": passed / len(records) if records else 0.0,
        "average_attempts": sum(attempts) / len(attempts) if attempts else 0.0,
        "result_file": str(result_path),
    }
    summary_path = result_path.with_name("summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots", nargs="*", type=Path,
        default=[ROOT / "results/java/full-matrix", ROOT / "results/js/full-matrix"],
    )
    parser.add_argument("--expected-cases", type=int, default=162)
    args = parser.parse_args()
    for root in args.roots:
        for result_path in sorted(root.rglob("*.jsonl")):
            summary_path = summarize(result_path, args.expected_cases)
            print(summary_path)


if __name__ == "__main__":
    main()
