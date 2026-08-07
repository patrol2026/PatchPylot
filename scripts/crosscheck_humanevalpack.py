#!/usr/bin/env python3
"""Run HumanEvalPack buggy and canonical solutions against their tests."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


LANGUAGES = {
    "cpp": "cpp",
    "go": "go",
    "java": "java",
    "js": "javascript",
    "python": "python",
    "rust": "rust",
}
DEFAULT_INPUT_DIR = Path("data")
DEFAULT_OUTPUT_DIR = Path("data/crosscheck")
DEFAULT_TIMEOUT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    return parser.parse_args()


def run(command: list[str], cwd: Path, timeout: int) -> tuple[str, str]:
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return "timeout", str(exc)
    if completed.returncode == 0:
        return "pass", completed.stdout + completed.stderr
    return "fail", completed.stdout + completed.stderr


def source_for(language: str, row: dict[str, Any], solution: str) -> str:
    declaration = row.get("declaration", "")
    test_setup = row.get("test_setup", "")
    test = row.get("test", "")
    if language == "python":
        return f"{declaration}\n{solution}\n{test}\n"
    if language == "javascript":
        return (
            "console.assert = (condition, ...args) => {\n"
            "  if (!condition) throw new Error(args.join(' ') || 'assertion failed');\n"
            "};\n"
            f"{declaration}\n{solution}\n{test}\n"
        )
    if language == "go":
        return f"{test_setup}\n{row.get('import', '')}\n{declaration}\n{solution}\n{test}\n"
    if language == "java":
        return f"{declaration}\n{solution}\n{test}\n"
    if language == "cpp":
        return f"{declaration}\n{solution}\n{test}\n"
    if language == "rust":
        return f"{declaration}\n{solution}\n{test}\n"
    raise ValueError(f"Unsupported language: {language}")


def execute(language: str, source: str, workspace: Path, timeout: int) -> tuple[str, str]:
    if language == "python":
        path = workspace / "main.py"
        path.write_text(source, encoding="utf-8")
        return run(["python3", str(path)], workspace, timeout)
    if language == "javascript":
        path = workspace / "main.js"
        path.write_text(source, encoding="utf-8")
        return run(["node", str(path)], workspace, timeout)
    if language == "java":
        path = workspace / "Main.java"
        path.write_text(source, encoding="utf-8")
        status, output = run(["javac", str(path)], workspace, timeout)
        return (status, output) if status != "pass" else run(["java", "-cp", str(workspace), "Main"], workspace, timeout)
    if language == "cpp":
        source_path = workspace / "main.cpp"
        binary_path = workspace / "main"
        source_path.write_text(source, encoding="utf-8")
        status, output = run(["g++", "-std=c++17", str(source_path), "-o", str(binary_path)], workspace, timeout)
        return (status, output) if status != "pass" else run([str(binary_path)], workspace, timeout)
    if language == "go":
        path = workspace / "main_test.go"
        path.write_text(source, encoding="utf-8")
        return run(["go", "test", str(path)], workspace, timeout)
    if language == "rust":
        source_path = workspace / "main.rs"
        binary_path = workspace / "main"
        source_path.write_text(source, encoding="utf-8")
        status, output = run(["rustc", "--test", str(source_path), "-o", str(binary_path)], workspace, timeout)
        return (status, output) if status != "pass" else run([str(binary_path)], workspace, timeout)
    raise ValueError(f"Unsupported language: {language}")


def check_case(language: str, row: dict[str, Any], timeout: int) -> dict[str, Any]:
    available_tool = {
        "python": "python3",
        "javascript": "node",
        "java": "javac",
        "cpp": "g++",
        "go": "go",
        "rust": "rustc",
    }[language]
    result: dict[str, Any] = {"task_id": row["task_id"], "language": language}
    if shutil.which(available_tool) is None:
        result.update({"buggy": "unavailable", "canonical": "unavailable", "detail": f"missing {available_tool}"})
        return result

    with tempfile.TemporaryDirectory(prefix="humanevalpack-") as temporary_dir:
        workspace = Path(temporary_dir)
        buggy_status, buggy_output = execute(language, source_for(language, row, row["buggy_solution"]), workspace, timeout)
        canonical_status, canonical_output = execute(language, source_for(language, row, row["canonical_solution"]), workspace, timeout)
    result.update(
        {
            "buggy": buggy_status,
            "canonical": canonical_status,
            "buggy_output": buggy_output[-2000:],
            "canonical_output": canonical_output[-2000:],
        }
    )
    return result


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []
    for config, language in LANGUAGES.items():
        input_path = args.input_dir / f"humanevalpack-{config}-test.jsonl"
        if not input_path.exists():
            continue
        with input_path.open(encoding="utf-8") as input_file:
            rows = [json.loads(line) for line in input_file if line.strip()]
        results = [check_case(language, row, args.timeout) for row in rows]
        all_results.extend(results)
        with (args.output_dir / f"{config}.jsonl").open("w", encoding="utf-8") as output_file:
            for result in results:
                output_file.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {"timeout_seconds": args.timeout, "languages": {}}
    for config in LANGUAGES:
        language_results = [result for result in all_results if result["language"] == LANGUAGES[config]]
        if not language_results:
            continue
        summary["languages"][config] = {
            "tasks": len(language_results),
            "buggy": dict(Counter(result["buggy"] for result in language_results)),
            "canonical": dict(Counter(result["canonical"] for result in language_results)),
        }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = ["# HumanEvalPack cross-check summary", "", f"Timeout per execution: {args.timeout} seconds", "", "| Language | Tasks | Buggy pass | Buggy fail | Canonical pass | Canonical fail | Unavailable |", "|---|---:|---:|---:|---:|---:|---:|"]
    for config, counts in summary["languages"].items():
        buggy = counts["buggy"]
        canonical = counts["canonical"]
        unavailable = buggy.get("unavailable", 0)
        lines.append(f"| {config} | {counts['tasks']} | {buggy.get('pass', 0)} | {buggy.get('fail', 0) + buggy.get('timeout', 0)} | {canonical.get('pass', 0)} | {canonical.get('fail', 0) + canonical.get('timeout', 0)} | {unavailable} |")
    (args.output_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", args.output_dir / "SUMMARY.md")


if __name__ == "__main__":
    main()
