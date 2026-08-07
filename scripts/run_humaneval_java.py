#!/usr/bin/env python3
"""Run a Java HumanEvalPack repair baseline with a local Ollama model."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys
import re
import time

from tree_sitter import Language, Parser
import tree_sitter_java

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patchpylot.agents.repair.java_agent import JavaRepairAgent
from patchpylot.agents.guidance.agent import RepairGuidanceAgent
from patchpylot.llm.client import LLMClient, load_llm_config
from patchpylot.utils.jsonl_io import read_jsonl
from patchpylot.utils.logger import logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/humanevalpack-java-test.jsonl")
    parser.add_argument("--model", default="llama3:8b")
    parser.add_argument("--prompt-variant", choices=("zero-shot", "few-shot", "cot"), default="zero-shot")
    parser.add_argument("--few-shot-count", type=int, default=2)
    parser.add_argument("--repair-attempts", type=int, default=1)
    parser.add_argument("--repair-guidance", choices=("raw", "heuristics", "llm"), default="heuristics")
    parser.add_argument("--guidance-model")
    parser.add_argument("--guidance-max-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--llm-timeout", type=int, default=300)
    parser.add_argument("--output", type=Path, default=ROOT / "results/llama3-8b/java")
    return parser.parse_args()


def format_examples(rows: list[dict], limit: int) -> str:
    sections = []
    for index, row in enumerate([r for r in rows if r.get("canonical_solution")][:limit], 1):
        sections.append(
            "\n".join(
                [
                    f"### Example {index} ({row.get('task_id', 'unknown')})",
                    "Problem:", row.get("instruction") or row.get("prompt") or "",
                    "Buggy implementation:", "```java", row.get("buggy_solution", ""), "```",
                    "Corrected implementation:", "```java", row.get("canonical_solution", ""), "```",
                ]
            )
        )
    return "\n\n".join(sections)


def _assertion_lines(test: str) -> dict[int, int]:
    """Map standardized correct-list indices to Java source lines."""
    parser = Parser(Language(tree_sitter_java.language()))
    tree = parser.parse(test.encode("utf-8"))
    candidates: list[dict[int, int]] = []

    def visit(node) -> None:
        if node.type == "method_invocation":
            name = node.child_by_field_name("name")
            arguments = node.child_by_field_name("arguments")
            if name is not None and name.text == b"asList" and arguments is not None:
                candidates.append({
                    index: argument.start_point[0] + 1
                    for index, argument in enumerate(arguments.named_children)
                })
        for child in node.named_children:
            visit(child)

    visit(tree.root_node)
    return max(candidates, key=len, default={})


def _instrument_test(test: str) -> str:
    """Report failed boolean indices while retaining the original test behavior."""
    marker = "if (correct.contains(false)) {"
    report = (
        'for (int patchpylotIndex = 0; patchpylotIndex < correct.size(); '
        'patchpylotIndex++) { '
        'if (!correct.get(patchpylotIndex)) '
        'System.err.println("PATCHPYLOT_ASSERTION_INDEX=" + patchpylotIndex); '
        '}\n        '
    )
    return test.replace(marker, report + marker, 1)


def evaluate(row: dict, implementation: str, timeout: int) -> tuple[bool, str, dict]:
    source = f"{row.get('declaration', '')}\n{implementation}\n"
    test = row.get("test", "")
    assertion_lines = _assertion_lines(test)
    imports = "\n".join(
        line for line in row.get("declaration", "").splitlines()
        if line.strip().startswith(("import ", "package "))
    )
    with tempfile.TemporaryDirectory(prefix="patchpylot-java-") as directory:
        root = Path(directory)
        (root / "Solution.java").write_text(source, encoding="utf-8")
        (root / "Main.java").write_text(
            f"{imports}\n{_instrument_test(test)}", encoding="utf-8"
        )
        try:
            compiled = subprocess.run(
                ["javac", "Solution.java", "Main.java"],
                cwd=root, capture_output=True, text=True, timeout=timeout,
            )
            if compiled.returncode:
                return False, compiled.stderr[-2000:], {
                    "assertion_indices": [], "test_lines": []
                }
            executed = subprocess.run(
                ["java", "Main"],
                cwd=root, capture_output=True, text=True, timeout=timeout,
            )
            diagnostic = (executed.stdout + executed.stderr)[-2000:]
            indices = [
                int(index)
                for index in re.findall(r"PATCHPYLOT_ASSERTION_INDEX=(\d+)", diagnostic)
            ]
            return executed.returncode == 0, diagnostic, {
                "assertion_indices": indices,
                "test_lines": [
                    assertion_lines[index]
                    for index in indices
                    if index in assertion_lines
                ],
            }
        except subprocess.TimeoutExpired as exc:
            return False, f"timeout: {exc}", {
                "assertion_indices": [], "test_lines": []
            }


def format_guidance_feedback(diagnostic: str, mode: str, metadata: dict) -> str:
    structured = []
    if metadata.get("assertion_indices"):
        structured.append(
            "Failed assertion indices: "
            + ", ".join(str(index) for index in metadata["assertion_indices"])
        )
    if metadata.get("test_lines"):
        structured.append(
            "Corresponding test source lines: "
            + ", ".join(str(line) for line in metadata["test_lines"])
        )
    prefix = "\n".join(structured)
    if mode == "raw":
        return f"{prefix}\n{diagnostic}" if prefix else diagnostic
    lines = []
    for line in diagnostic.splitlines():
        line = re.sub(r"^\s*at .*", "", line).strip()
        if line and line not in lines:
            lines.append(line)
    cleaned = "\n".join(lines) or "(no diagnostic output)"
    return f"{prefix}\n{cleaned}" if prefix else cleaned


def main() -> None:
    args = parse_args()
    if shutil.which("javac") is None:
        raise SystemExit("javac is required but was not found on PATH")
    rows = list(read_jsonl(args.dataset))
    reference_rows = list(read_jsonl(args.dataset))
    preferred_ids = {"Java/0", "Java/2"}
    selected_references = [
        row for row in reference_rows if str(row.get("task_id")) in preferred_ids
    ][: args.few_shot_count]
    reference_ids = {str(row.get("task_id")) for row in selected_references}
    few_shot_examples = format_examples(selected_references, args.few_shot_count) if args.prompt_variant != "zero-shot" else ""
    # Keep the two solved references out of every evaluation variant, matching
    # the Python 162-task protocol. They remain available only as examples.
    rows = [row for row in rows if str(row.get("task_id")) not in reference_ids]
    rows = rows[: args.limit]
    config = load_llm_config(provider="ollama", model=args.model, max_tokens=args.max_tokens, temperature=0.0)
    config.timeout = args.llm_timeout
    config.max_retries = 0
    agent = JavaRepairAgent(LLMClient(config), prompt_variant=args.prompt_variant)
    guidance_agent = None
    guidance_config = None
    if args.repair_guidance == "llm" and args.repair_attempts > 1:
        guidance_config = load_llm_config(
            provider="ollama", model=args.guidance_model or args.model,
            max_tokens=args.guidance_max_tokens, temperature=0.0,
        )
        guidance_config.timeout = args.llm_timeout
        guidance_config.max_retries = 0
        guidance_agent = RepairGuidanceAgent(LLMClient(guidance_config), mode="patchpylot")
    args.output.mkdir(parents=True, exist_ok=True)
    logger.rule("PatchPylot Java HumanEvalPack run")
    logger.kv("Run configuration", {
        "dataset": args.dataset,
        "model": args.model,
        "guidance_model": args.guidance_model if guidance_agent else None,
        "prompt_variant": args.prompt_variant,
        "repair_attempts": args.repair_attempts,
        "repair_guidance": args.repair_guidance,
        "limit": args.limit,
    })
    output_path = args.output / "java-baseline.jsonl"
    passed = 0
    with output_path.open("w", encoding="utf-8") as output:
        for row in rows:
            logger.task_header(
                str(row.get("task_id")),
                entry_point=row.get("entry_point"),
                task=row.get("prompt") or row.get("instruction"),
                metadata={"model": args.model},
            )
            generation_started = time.perf_counter()
            logger.stage_started(
                "Repair generation", mode="LLM",
                details={"model": args.model, "attempt": f"1/{args.repair_attempts}"},
            )
            sanitizer_error = None
            try:
                result = agent.repair(row, few_shot_examples=few_shot_examples)
            except (ValueError, RuntimeError) as exc:
                sanitizer_error = str(exc)
                logger.error(f"{row.get('task_id')}: sanitizer failure: {exc}")
                result = None
            if result is None:
                record = {
                    "task_id": row.get("task_id"), "model": args.model,
                    "pass_at_1": False, "diagnostic": sanitizer_error,
                    "diagnostic_metadata": {
                        "assertion_indices": [], "test_lines": []
                    }, "attempts_used": 0,
                    "repair_guidance": args.repair_guidance, "guidance": [],
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                logger.result_status(False, label=f"{row.get('task_id')} pass@1")
                continue
            logger.stage_finished(
                "Repair generation", success=not bool(result.error),
                elapsed_sec=result.elapsed_sec,
                details={"attempt": 1},
            )
            logger.code(
                f"{row.get('declaration', '').rstrip()}\n{result.sanitized_code}",
                title="Generated Java code", language="java",
            )
            attempts = [result]
            evaluation_started = time.perf_counter()
            ok, diagnostic, diagnostic_metadata = evaluate(
                row, result.sanitized_code, 10
            )
            logger.stage_finished(
                "Test evaluation", success=True,
                elapsed_sec=time.perf_counter() - evaluation_started,
                details={"passed": ok, "metadata": diagnostic_metadata},
            )
            if not ok:
                logger.text_panel(
                    diagnostic,
                    title="Java execution diagnostics",
                    border_style="yellow",
                )
            guidance_records = []
            for _ in range(1, args.repair_attempts):
                if ok:
                    break
                feedback = format_guidance_feedback(
                    diagnostic, args.repair_guidance, diagnostic_metadata
                )
                logger.text_panel(
                    feedback,
                    title=f"Java failure feedback ({args.repair_guidance})",
                    border_style="yellow",
                )
                guidance = ""
                guidance_result = None
                if guidance_agent is not None:
                    logger.stage_started(
                        "Repair guidance", mode="LLM",
                        details={"attempt": f"{len(attempts) + 1}/{args.repair_attempts}"},
                    )
                    guidance_result = guidance_agent.guide(
                        problem=row.get("prompt") or row.get("instruction") or "",
                        declaration=row.get("declaration", ""),
                        current_code=attempts[-1].sanitized_code,
                        feedback=feedback,
                        language="java",
                    )
                    guidance = guidance_result.raw_response
                    guidance_records.append(guidance_result.__dict__)
                    logger.stage_finished(
                        "Repair guidance", success=not bool(guidance_result.error),
                        elapsed_sec=guidance_result.elapsed_sec,
                    )
                    logger.text_panel(
                        guidance,
                        title="Java LLM repair guidance",
                        border_style="magenta",
                    )
                logger.stage_started(
                    "Repair revision", mode="LLM",
                    details={"attempt": f"{len(attempts) + 1}/{args.repair_attempts}"},
                )
                result = agent.repair_revision(
                    row,
                    current_code=attempts[-1].sanitized_code,
                    feedback=feedback,
                    guidance=guidance,
                    few_shot_examples=few_shot_examples,
                )
                attempts.append(result)
                logger.stage_finished(
                    "Repair revision", success=not bool(result.error),
                    elapsed_sec=result.elapsed_sec,
                    details={"attempt": len(attempts)},
                )
                logger.code(
                    f"{row.get('declaration', '').rstrip()}\n{result.sanitized_code}",
                    title=f"Generated full code (attempt {len(attempts)})",
                    language="java",
                )
                ok, diagnostic, diagnostic_metadata = evaluate(
                    row, result.sanitized_code, 10
                )
            passed += int(ok)
            record = {
                "task_id": row.get("task_id"), "model": args.model,
                "pass_at_1": ok, "diagnostic": diagnostic,
                "diagnostic_metadata": diagnostic_metadata,
                "attempts_used": len(attempts),
                "llm": result.__dict__,
                "attempt_history": [attempt.__dict__ for attempt in attempts],
                "repair_guidance": args.repair_guidance,
                "guidance": guidance_records,
            }
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            logger.result_status(ok, label=f"{row.get('task_id')} pass@1")
            logger.kv("Case result", {
                "passed tests": "pass@1" if ok else "failed",
                "pass@1": ok,
                "attempts used": len(attempts),
            })
            logger.info(f"Progress: {passed}/{len(rows)} cases passed")
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps({
        "language": "java",
        "model": args.model,
        "dataset": str(args.dataset),
        "prompt_variant": args.prompt_variant,
        "repair_attempts": args.repair_attempts,
        "repair_guidance": args.repair_guidance,
        "cases": len(rows),
        "passed_cases": passed,
        "pass_at_1": passed / len(rows) if rows else 0.0,
        "result_file": str(output_path),
    }, indent=2) + "\n", encoding="utf-8")
    logger.rule("Run complete")
    logger.kv("Final results", {
        "cases": len(rows),
        "passed cases": f"{passed}/{len(rows)}",
        "pass@1": f"{passed / len(rows):.2%}" if rows else "0.00%",
    })


if __name__ == "__main__":
    main()
