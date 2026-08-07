#!/usr/bin/env python3
"""Run a JavaScript HumanEvalPack repair baseline with a local Ollama model."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import sys
import time

from tree_sitter import Language, Parser
import tree_sitter_javascript

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patchpylot.agents.guidance.agent import RepairGuidanceAgent
from patchpylot.agents.repair.javascript_agent import JavaScriptRepairAgent
from patchpylot.llm.client import LLMClient, load_llm_config
from patchpylot.utils.jsonl_io import read_jsonl
from patchpylot.utils.logger import logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/humanevalpack-js-test.jsonl")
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
    parser.add_argument("--output", type=Path, default=ROOT / "results/llama3-8b/javascript")
    return parser.parse_args()


def format_examples(rows: list[dict], limit: int) -> str:
    sections = []
    for index, row in enumerate([r for r in rows if r.get("canonical_solution")][:limit], 1):
        sections.append("\n".join([
            f"### Example {index} ({row.get('task_id', 'unknown')})",
            "Problem:", row.get("instruction") or row.get("prompt") or "",
            "Buggy implementation:", "```javascript", row.get("buggy_solution", ""), "```",
            "Corrected implementation:", "```javascript", row.get("canonical_solution", ""), "```",
        ]))
    return "\n\n".join(sections)


def assertion_lines(test: str) -> dict[int, int]:
    parser = Parser(Language(tree_sitter_javascript.language()))
    tree = parser.parse(test.encode("utf-8"))
    calls = []

    def visit(node) -> None:
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is not None and function.text == b"console.assert":
                calls.append(node.start_point[0] + 1)
        for child in node.named_children:
            visit(child)

    visit(tree.root_node)
    return {index: line for index, line in enumerate(calls)}


def instrument_test(test: str) -> str:
    prefix = """\nlet __patchpylotAssertionIndex = 0;
function __patchpylotAssert(condition, ...args) {
  if (!condition) console.error('PATCHPYLOT_ASSERTION_INDEX=' + __patchpylotAssertionIndex);
  __patchpylotAssertionIndex += 1;
}
"""
    return prefix + test.replace("console.assert(", "__patchpylotAssert(")


def evaluate(row: dict, implementation: str, timeout: int) -> tuple[bool, str, dict]:
    source = f"{row.get('declaration', '')}\n{implementation}\n"
    test = row.get("test", "")
    lines = assertion_lines(test)
    with tempfile.TemporaryDirectory(prefix="patchpylot-javascript-") as directory:
        path = Path(directory) / "case.js"
        path.write_text(source + instrument_test(test), encoding="utf-8")
        try:
            completed = subprocess.run(
                ["node", str(path)], capture_output=True, text=True,
                timeout=timeout, check=False,
            )
            diagnostic = (completed.stdout + completed.stderr).replace(str(path), "<temp>/case.js")[-2000:]
            indices = [int(value) for value in re.findall(r"PATCHPYLOT_ASSERTION_INDEX=(\d+)", diagnostic)]
            return completed.returncode == 0, diagnostic, {
                "assertion_indices": indices,
                "test_lines": [lines[index] for index in indices if index in lines],
            }
        except subprocess.TimeoutExpired as exc:
            return False, f"timeout: {exc}", {"assertion_indices": [], "test_lines": []}


def feedback(diagnostic: str, mode: str, metadata: dict) -> str:
    prefix = []
    if metadata.get("assertion_indices"):
        prefix.append("Failed assertion indices: " + ", ".join(map(str, metadata["assertion_indices"])))
    if metadata.get("test_lines"):
        prefix.append("Corresponding test source lines: " + ", ".join(map(str, metadata["test_lines"])))
    if mode == "raw":
        return "\n".join(prefix + [diagnostic])
    lines = []
    for line in diagnostic.splitlines():
        line = re.sub(r"^\s*at .*", "", line).strip()
        if line and line not in lines:
            lines.append(line)
    return "\n".join(prefix + (lines or ["(no diagnostic output)"]))


def main() -> None:
    args = parse_args()
    if shutil.which("node") is None:
        raise SystemExit("node is required but was not found on PATH")
    all_rows = list(read_jsonl(args.dataset))
    reference_rows = [row for row in all_rows if str(row.get("task_id")) in {"JavaScript/0", "JavaScript/2"}]
    reference_ids = {str(row.get("task_id")) for row in reference_rows[: args.few_shot_count]}
    rows = [row for row in all_rows if str(row.get("task_id")) not in reference_ids][: args.limit]
    examples = format_examples(reference_rows, args.few_shot_count) if args.prompt_variant != "zero-shot" else ""
    config = load_llm_config(provider="ollama", model=args.model, max_tokens=args.max_tokens, temperature=0.0)
    config.timeout = args.llm_timeout
    config.max_retries = 0
    agent = JavaScriptRepairAgent(LLMClient(config), prompt_variant=args.prompt_variant)
    guidance_agent = None
    if args.repair_guidance == "llm" and args.repair_attempts > 1:
        guidance_config = load_llm_config(provider="ollama", model=args.guidance_model or args.model, max_tokens=args.guidance_max_tokens, temperature=0.0)
        guidance_config.timeout = args.llm_timeout
        guidance_config.max_retries = 0
        guidance_agent = RepairGuidanceAgent(LLMClient(guidance_config), mode="patchpylot")
    args.output.mkdir(parents=True, exist_ok=True)
    logger.rule("PatchPylot JavaScript HumanEvalPack run")
    logger.kv("Run configuration", {
        "dataset": args.dataset,
        "model": args.model,
        "guidance_model": args.guidance_model if guidance_agent else None,
        "prompt_variant": args.prompt_variant,
        "repair_attempts": args.repair_attempts,
        "repair_guidance": args.repair_guidance,
        "limit": args.limit,
    })
    output_path = args.output / "javascript-baseline.jsonl"
    passed = 0
    with output_path.open("w", encoding="utf-8") as output:
        for row in rows:
            logger.task_header(
                str(row.get("task_id")),
                entry_point=row.get("entry_point"),
                task=row.get("prompt") or row.get("instruction"),
                metadata={"model": args.model},
            )
            logger.stage_started(
                "Repair generation", mode="LLM",
                details={"model": args.model, "attempt": f"1/{args.repair_attempts}"},
            )
            result = agent.repair(row, few_shot_examples=examples)
            logger.stage_finished(
                "Repair generation", success=not bool(result.error),
                elapsed_sec=result.elapsed_sec, details={"attempt": 1},
            )
            logger.code(
                f"{row.get('declaration', '').rstrip()}\n{result.sanitized_code}",
                title="Generated JavaScript code", language="javascript",
            )
            attempts = [result]
            evaluation_started = time.perf_counter()
            ok, diagnostic, metadata = evaluate(row, result.sanitized_code, 10)
            logger.stage_finished(
                "Test evaluation", success=True,
                elapsed_sec=time.perf_counter() - evaluation_started,
                details={"passed": ok, "metadata": metadata},
            )
            if not ok:
                logger.text_panel(
                    diagnostic,
                    title="JavaScript execution diagnostics",
                    border_style="yellow",
                )
            guidance_records = []
            for _ in range(1, args.repair_attempts):
                if ok:
                    break
                repair_feedback = feedback(diagnostic, args.repair_guidance, metadata)
                logger.text_panel(
                    repair_feedback,
                    title=f"JavaScript failure feedback ({args.repair_guidance})",
                    border_style="yellow",
                )
                guidance = ""
                if guidance_agent is not None:
                    logger.stage_started(
                        "Repair guidance", mode="LLM",
                        details={"attempt": f"{len(attempts) + 1}/{args.repair_attempts}"},
                    )
                    guidance_result = guidance_agent.guide(
                        problem=row.get("prompt") or row.get("instruction") or "",
                        declaration=row.get("declaration", ""),
                        current_code=attempts[-1].sanitized_code,
                        feedback=repair_feedback,
                        language="javascript",
                    )
                    guidance = guidance_result.raw_response
                    guidance_records.append(guidance_result.__dict__)
                    logger.stage_finished(
                        "Repair guidance", success=not bool(guidance_result.error),
                        elapsed_sec=guidance_result.elapsed_sec,
                    )
                    logger.text_panel(
                        guidance,
                        title="JavaScript LLM repair guidance",
                        border_style="magenta",
                    )
                logger.stage_started(
                    "Repair revision", mode="LLM",
                    details={"attempt": f"{len(attempts) + 1}/{args.repair_attempts}"},
                )
                result = agent.repair_revision(row, attempts[-1].sanitized_code, repair_feedback, guidance, examples)
                attempts.append(result)
                logger.stage_finished(
                    "Repair revision", success=not bool(result.error),
                    elapsed_sec=result.elapsed_sec,
                    details={"attempt": len(attempts)},
                )
                logger.code(
                    f"{row.get('declaration', '').rstrip()}\n{result.sanitized_code}",
                    title=f"Generated full code (attempt {len(attempts)})",
                    language="javascript",
                )
                ok, diagnostic, metadata = evaluate(row, result.sanitized_code, 10)
            passed += int(ok)
            output.write(json.dumps({
                "task_id": row.get("task_id"), "model": args.model,
                "pass_at_1": ok, "diagnostic": diagnostic,
                "diagnostic_metadata": metadata, "attempts_used": len(attempts),
                "repair_guidance": args.repair_guidance,
                "guidance": guidance_records,
                "attempt_history": [attempt.__dict__ for attempt in attempts],
            }, ensure_ascii=False) + "\n")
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
        "language": "javascript",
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
