"""Execution-based evaluation for Python HumanEvalPack repairs."""

from __future__ import annotations

import ast
import copy
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _isolated_assertions(test_source: str) -> list[str]:
    """Return test programs with one original assertion active at a time.

    Assertions remain inside their original helper function, preserving local
    variables created by loops and randomized fixtures.
    """
    tree = ast.parse(test_source)
    assertions = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    isolated: list[str] = []
    for target in assertions:
        target_location = (target.lineno, target.col_offset)
        transformed = copy.deepcopy(tree)

        class AssertionSelector(ast.NodeTransformer):
            def visit_Assert(self, node: ast.Assert):  # type: ignore[override]
                if (node.lineno, node.col_offset) == target_location:
                    return node
                replacement = ast.copy_location(ast.Pass(), node)
                return replacement

        transformed = AssertionSelector().visit(transformed)
        ast.fix_missing_locations(transformed)
        isolated.append(ast.unparse(transformed))
    return isolated


def _run_source(source: str, timeout_seconds: int) -> tuple[str, str]:
    def redact_runtime_paths(output: str, path: Path) -> str:
        return output.replace(str(path), "<temp>/case.py").replace(
            sys.executable,
            "<python>",
        )

    with tempfile.TemporaryDirectory(prefix="patchpylot-eval-") as directory:
        path = Path(directory) / "case.py"
        path.write_text(source, encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return "timeout", redact_runtime_paths(str(exc), path)
        output = (completed.stdout + completed.stderr).strip()
    output = redact_runtime_paths(output, path)
    return ("pass" if completed.returncode == 0 else "fail"), output[-2000:]


def evaluate_solution(
    row: dict[str, Any],
    solution: str,
    timeout_seconds: int = 10,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run every assertion independently and return repair metrics."""
    declaration = row.get("declaration", "")
    test_setup = row.get("test_setup", "")
    base = f"{declaration}\n{solution}\n{test_setup}\n"
    assertions = _isolated_assertions(row.get("test", ""))

    if not assertions:
        status, output = _run_source(base + row.get("test", ""), timeout_seconds)
        details = [{"index": 0, "status": status, "output": output}]
    else:
        def run_assertion(item: tuple[int, str]) -> dict[str, Any]:
            index, isolated_test = item
            status, output = _run_source(base + isolated_test, timeout_seconds)
            return {"index": index, "status": status, "output": output}

        worker_count = max(1, min(max_workers, len(assertions)))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            details = list(executor.map(run_assertion, enumerate(assertions)))

    passed = sum(detail["status"] == "pass" for detail in details)
    total = len(details)
    return {
        "pass_at_1": total > 0 and passed == total,
        "average_pass_rate": passed / total if total else 0.0,
        "passed_tests": passed,
        "total_tests": total,
        "test_results": details,
    }
