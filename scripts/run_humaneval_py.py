#!/usr/bin/env python3
"""Stream the Qwen3 Python HumanEvalPack repair baseline to JSONL."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
FEW_SHOT_DATASET = ROOT / "data/sampled/examples/humanevalpack-python.jsonl"
sys.path.insert(0, str(ROOT / "src"))

from patchpylot.eval.eval import evaluate_solution  # noqa: E402
from patchpylot.agents.guidance.agent import RepairGuidanceAgent  # noqa: E402
from patchpylot.agents.repair.agent import PythonRepairAgent  # noqa: E402
from patchpylot.llm.client import (  # noqa: E402
    LLMClient,
    load_guidance_config,
    load_llm_config,
)
from patchpylot.utils.jsonl_io import append_jsonl, read_jsonl  # noqa: E402
from patchpylot.utils.logger import logger  # noqa: E402
from patchpylot.utils.prompt_renderer import (  # noqa: E402
    FEW_SHOT_COUNT,
    format_few_shot_examples,
    normalize_prompt_variant,
)


def slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")


def display_path(path: Path) -> str:
    """Return project-relative paths in reports and summaries."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return f"<external>/{path.name}"


def append_report(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(text)


def _diagnostic_signature(output: str) -> str:
    """Extract a stable exception signature without assertion-specific inputs."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception):(?:\s|$)", line):
            return re.sub(r"\s+", " ", line)
        if line.endswith("Error") or line.endswith("Exception"):
            return line
    return re.sub(r"\s+", " ", lines[-1] if lines else "(no diagnostic output)")


def format_repair_feedback(evaluation: dict, mode: str = "heuristics") -> str:
    lines = [
        f"Overall result: {evaluation['passed_tests']}/{evaluation['total_tests']} "
        f"tests passed ({evaluation['average_pass_rate']:.2%})."
    ]
    failures = [
        detail for detail in evaluation["test_results"] if detail["status"] != "pass"
    ]
    if mode == "raw":
        for detail in failures:
            lines.append(f"Assertion [{detail['index']}] failed:")
            lines.append(detail.get("output", "").strip() or "(no diagnostic output)")
        return "\n".join(lines)

    grouped: dict[tuple[str, str], list[int]] = {}
    for detail in failures:
        key = (
            detail["status"],
            _diagnostic_signature(detail.get("output", "")),
        )
        grouped.setdefault(key, []).append(detail["index"])
    for (_, output), indices in grouped.items():
        index_label = ", ".join(str(index) for index in indices)
        lines.append(f"Assertions [{index_label}] share this diagnostic:")
        lines.append(output)
    return "\n".join(lines)


def format_attempt_history(attempt_records: list[dict], limit: int = 3) -> str:
    """Render bounded repair memory without allowing prompt growth to explode."""
    recent = attempt_records[-limit:]
    sections = []
    for record in recent:
        evaluation = record["evaluation"]
        sections.append(
            "\n".join(
                (
                    f"### Attempt {record['attempt']}",
                    f"Outcome: {evaluation['passed_tests']}/{evaluation['total_tests']} "
                    f"tests passed ({evaluation['average_pass_rate']:.2%}); "
                    f"pass@1={evaluation['pass_at_1']}",
                    f"Repeated previous body: {record.get('unchanged_from_previous', False)}",
                    "Candidate body:",
                    "```python",
                    record["sanitized_code"],
                    "```",
                )
            )
        )
    return "\n\n".join(sections)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/humanevalpack-python-test.jsonl"
    )
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument(
        "--guidance-model",
        help="Separate guidance-agent model; defaults to GUIDANCE_MODEL or --model.",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--prompt-variant",
        default="zero-shot",
        choices=(
            "zero-shot", "few-shot", "cot", "patchpylot", "self-repair", "mu-fix"
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--guidance-max-tokens",
        type=int,
        default=512,
        help="Maximum output tokens for the guidance agent.",
    )
    parser.add_argument(
        "--repair-guidance",
        choices=("raw", "heuristics", "llm"),
        default="llm",
        help="Ablation: raw assertions, heuristic diagnostics, or LLM guidance.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--llm-timeout", type=int, default=300)
    parser.add_argument("--test-timeout", type=int, default=10)
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=4,
        help="Maximum assertions evaluated concurrently per candidate.",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--failed-from-results",
        type=Path,
        help="Evaluate only task IDs that failed in a previous JSONL run.",
    )
    parser.add_argument(
        "--repair-attempts",
        type=int,
        default=10,
        help="PatchPylot revision attempts; other variants remain one-shot.",
    )
    parser.add_argument(
        "--repair-mode",
        choices=("repair", "no_repair"),
        default="repair",
        help="Run the PatchPylot repair loop or the one-shot no-repair baseline.",
    )
    parser.add_argument(
        "--conversation-mode",
        choices=("conversational", "stateless"),
        default="conversational",
        help="Use LangChain message history across repair attempts or isolate calls.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timestamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S")
    model_slug = slug(args.model)
    dataset_name = slug(args.dataset.stem.removesuffix("-test"))
    normalized_variant = normalize_prompt_variant(args.prompt_variant)
    guidance_mode = args.repair_guidance
    variant_root = args.output_root / model_slug / normalized_variant
    repair_variants = {"patchpylot", "self_repair", "mu_fix"}
    if normalized_variant in repair_variants:
        variant_root = variant_root / args.repair_mode
        if args.repair_mode == "repair" and normalized_variant == "patchpylot":
            variant_root = variant_root / guidance_mode
    run_dir = variant_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / f"{dataset_name}_{model_slug}_{timestamp}.jsonl"
    summary_path = run_dir / f"summary_{dataset_name}_{model_slug}_{timestamp}.json"
    report_path = run_dir / f"evaluation_report_{dataset_name}_{model_slug}_{timestamp}.txt"
    report_path.write_text(
        f"PatchPylot evaluation report\nmodel={args.model}\n"
        f"dataset={display_path(args.dataset)}\n\n",
        encoding="utf-8",
    )

    rows = list(read_jsonl(args.dataset))
    if args.failed_from_results:
        previous_rows = list(read_jsonl(args.failed_from_results))
        failed_task_ids = {
            str(previous.get("task_id"))
            for previous in previous_rows
            if not previous.get("evaluation", {}).get("pass_at_1", False)
        }
        rows = [row for row in rows if str(row.get("task_id")) in failed_task_ids]
        logger.info(
            f"Filtered to {len(rows)} task(s) failed by "
            f"{display_path(args.failed_from_results)}"
        )
    few_shot_rows = list(read_jsonl(FEW_SHOT_DATASET))
    reference_rows = [row for row in few_shot_rows if row.get("canonical_solution")][
        :FEW_SHOT_COUNT
    ]
    reference_task_ids = {
        str(row.get("task_id")) for row in reference_rows
    }
    if normalized_variant in {"few_shot", "cot", "patchpylot", "mu_fix"}:
        evaluation_rows = [
            row for row in rows if str(row.get("task_id")) not in reference_task_ids
        ]
    else:
        evaluation_rows = rows
    few_shot_examples = format_few_shot_examples(
        few_shot_rows,
        FEW_SHOT_COUNT,
        include_rationale=normalized_variant in {"cot", "patchpylot", "mu_fix"},
    )

    config = load_llm_config(
        provider="ollama",
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    config.timeout = args.llm_timeout
    config.max_retries = 0
    agent = PythonRepairAgent(
        LLMClient(config),
        prompt_variant=args.prompt_variant,
        conversational=args.conversation_mode == "conversational",
    )
    guidance_agent = None
    guidance_config = None
    if (
        normalized_variant in {"patchpylot", "self_repair", "mu_fix"}
        and args.repair_mode == "repair"
        and (normalized_variant != "patchpylot" or guidance_mode == "llm")
    ):
        guidance_config = load_guidance_config(
            provider="ollama",
            model=args.guidance_model or args.model,
            max_tokens=args.guidance_max_tokens,
            temperature=0.0,
        )
        guidance_config.timeout = args.llm_timeout
        guidance_config.max_retries = 0
        guidance_agent = RepairGuidanceAgent(
            LLMClient(guidance_config), mode=normalized_variant
        )

    logger.rule("PatchPylot Python HumanEvalPack run")
    logger.kv(
        "Run configuration",
        {
            "dataset": display_path(args.dataset),
            "few_shot_dataset": display_path(FEW_SHOT_DATASET),
            "model": args.model,
            "guidance_model": guidance_config.model if guidance_config else None,
            "prompt_variant": args.prompt_variant,
            "conversation_mode": args.conversation_mode,
            "few_shot_count": len(reference_rows)
            if normalized_variant in {"few_shot", "cot", "patchpylot", "mu_fix"}
            else 0,
            "excluded_reference_tasks": sorted(reference_task_ids)
            if normalized_variant in {"few_shot", "cot", "patchpylot", "mu_fix"}
            else [],
            "max_tokens": args.max_tokens,
            "llm_timeout": f"{args.llm_timeout}s",
            "test_timeout": f"{args.test_timeout}s",
            "eval_workers": args.eval_workers,
            "repair_attempts": args.repair_attempts
            if normalized_variant in repair_variants and args.repair_mode == "repair"
            else 1,
            "repair_mode": args.repair_mode
            if normalized_variant in repair_variants
            else "not_applicable",
            "guidance_agent": guidance_agent is not None,
            "repair_guidance": guidance_mode
            if normalized_variant in repair_variants
            else "not_applicable",
            "guidance_max_tokens": args.guidance_max_tokens
            if guidance_agent is not None
            else 0,
            "limit": args.limit if args.limit is not None else "all",
        },
    )

    counts = Counter()
    pass_at_1: list[float] = []
    pass_rates: list[float] = []
    input_tokens: list[int] = []
    output_tokens: list[int] = []
    elapsed: list[float] = []
    repair_attempts_used: list[int] = []
    iteration_metrics: dict[int, dict[str, list[float]]] = {}
    stagnation_events = 0
    processed = 0
    seen = 0

    for row in evaluation_rows:
        if seen < args.start:
            seen += 1
            continue
        if args.limit is not None and processed >= args.limit:
            break
        started = time.perf_counter()
        record: dict = {"task_id": row.get("task_id"), "model": args.model}
        task_id = str(row.get("task_id", "unknown"))
        agent.reset_conversation()
        problem = row.get("instruction") or row.get("prompt") or row.get("docstring")
        logger.task_header(
            task_id,
            entry_point=row.get("entry_point"),
            task=problem,
            metadata={"model": args.model, "case": f"{processed + 1}"},
        )
        try:
            max_attempts = (
                args.repair_attempts
                if normalized_variant in repair_variants
                and args.repair_mode == "repair"
                else 1
            )
            repair = None
            evaluation = None
            best_repair = None
            best_evaluation = None
            attempt_records = []
            feedback = ""
            guidance = ""
            understanding = ""
            if normalized_variant == "mu_fix" and guidance_agent is not None:
                understanding_result = guidance_agent.understand(
                    problem=row.get("prompt", ""),
                    declaration=row.get("declaration", ""),
                    test=row.get("test", ""),
                )
                understanding = understanding_result.raw_response
                logger.text_panel(
                    understanding,
                    title="µFiX specification understanding",
                    border_style="cyan",
                )
            for attempt_number in range(1, max_attempts + 1):
                attempt_started = time.perf_counter()
                conversation_memory = format_attempt_history(attempt_records)
                logger.stage_started(
                    "Repair generation",
                    mode="LLM" if attempt_number == 1 else "LLM revision",
                    details={
                        "model": args.model,
                        "attempt": f"{attempt_number}/{max_attempts}",
                        "max_tokens": args.max_tokens,
                    },
                )
                guidance_result = None
                if attempt_number == 1:
                    repair = agent.repair(
                        row["buggy_solution"],
                        prompt=row.get("prompt", ""),
                        declaration=row.get("declaration", ""),
                        entry_point=row.get("entry_point", ""),
                        understanding=understanding,
                        few_shot_examples=few_shot_examples,
                    )
                else:
                    if guidance_agent is not None:
                        guidance_started = time.perf_counter()
                        logger.stage_started(
                            "Repair guidance",
                            mode="LLM",
                            details={
                                "model": guidance_config.model,
                                "attempt": f"{attempt_number}/{max_attempts}",
                                "max_tokens": args.guidance_max_tokens,
                            },
                        )
                        guidance_result = guidance_agent.guide(
                            problem=row.get("prompt", ""),
                            declaration=row.get("declaration", ""),
                            current_code=best_repair.sanitized_code,
                            feedback=feedback,
                            history=conversation_memory,
                            understanding=understanding,
                        )
                        guidance = guidance_result.raw_response
                        logger.stage_finished(
                            "Repair guidance",
                            success=not bool(guidance_result.error),
                            elapsed_sec=guidance_result.elapsed_sec,
                            details={"attempt": attempt_number},
                        )
                        if guidance:
                            logger.text_panel(
                                guidance,
                                title=f"Repair guidance (after attempt {attempt_number})",
                                border_style="magenta",
                            )
                    repair = agent.repair_revision(
                        current_code=best_repair.sanitized_code,
                        prompt=row.get("prompt", ""),
                        declaration=row.get("declaration", ""),
                        entry_point=row.get("entry_point", ""),
                        understanding=understanding,
                        feedback=feedback,
                        guidance=guidance,
                        history=conversation_memory,
                        few_shot_examples=few_shot_examples,
                    )
                logger.stage_finished(
                    "Repair generation",
                    success=not bool(repair.error),
                    elapsed_sec=repair.elapsed_sec,
                    details={"attempt": attempt_number},
                )
                full_code = "\n".join(
                    part
                    for part in (row.get("declaration", "").rstrip(), repair.sanitized_code)
                    if part
                )
                logger.code(full_code, title=f"Generated full code (attempt {attempt_number})")
                unchanged_from_previous = (
                    attempt_number > 1
                    and best_repair is not None
                    and repair.sanitized_code.strip()
                    == best_repair.sanitized_code.strip()
                )
                if unchanged_from_previous:
                    stagnation_events += 1
                    logger.warning(
                        "The revision produced the same function body as the "
                        "previous candidate; requesting a different strategy "
                        "on the next iteration."
                    )
                evaluation = evaluate_solution(
                    row,
                    repair.sanitized_code,
                    args.test_timeout,
                    max_workers=args.eval_workers,
                )
                attempt_records.append(
                    {
                        "attempt": attempt_number,
                        "sanitized_code": repair.sanitized_code,
                        "llm": repair.__dict__,
                        "guidance": guidance_result.__dict__ if guidance_result else None,
                        "understanding": understanding or None,
                        "conversation_memory": conversation_memory,
                        "conversation_messages": agent.conversation_snapshot(),
                        "unchanged_from_previous": unchanged_from_previous,
                        "evaluation": evaluation,
                    }
                )
                if best_evaluation is None or evaluation["average_pass_rate"] > best_evaluation["average_pass_rate"]:
                    best_repair = repair
                    best_evaluation = evaluation
                logger.stage_finished(
                    "Test evaluation",
                    success=True,
                    elapsed_sec=time.perf_counter() - attempt_started - repair.elapsed_sec,
                    details={
                        "attempt": attempt_number,
                        "passed": f"{evaluation['passed_tests']}/{evaluation['total_tests']}",
                        "pass_ratio": f"{evaluation['average_pass_rate']:.2%}",
                    },
                )
                if evaluation["pass_at_1"]:
                    break
                feedback_mode = (
                    "raw" if normalized_variant == "self_repair" else guidance_mode
                )
                feedback = format_repair_feedback(evaluation, mode=feedback_mode)
                if unchanged_from_previous:
                    feedback += (
                        "\n\nSTAGNATION WARNING: The latest candidate is identical "
                        "to the previous candidate and still fails. Propose a "
                        "materially different, general repair strategy; do not "
                        "repeat the same patch."
                    )
                logger.text_panel(
                    feedback,
                    title=f"Failure diagnostics ({feedback_mode}, attempt {attempt_number})",
                    border_style="yellow",
                )

            repair = best_repair
            evaluation = best_evaluation
            best_rate_so_far = 0.0
            solved_so_far = False
            for iteration in range(1, max_attempts + 1):
                observed_index = min(iteration - 1, len(attempt_records) - 1)
                observed_record = attempt_records[observed_index]
                observed = observed_record["evaluation"]
                best_rate_so_far = max(
                    best_rate_so_far,
                    float(observed["average_pass_rate"]),
                )
                solved_so_far = solved_so_far or bool(observed["pass_at_1"])
                cumulative_repair_time = 0.0
                cumulative_guidance_time = 0.0
                cumulative_input_tokens = 0
                cumulative_output_tokens = 0
                cumulative_guidance_input_tokens = 0
                cumulative_guidance_output_tokens = 0
                for completed_record in attempt_records[: observed_index + 1]:
                    repair_llm = completed_record["llm"]
                    cumulative_repair_time += float(repair_llm.get("elapsed_sec") or 0)
                    repair_usage = (repair_llm.get("metrics") or {}).get("token_usage") or {}
                    cumulative_input_tokens += int(repair_usage.get("input_tokens") or 0)
                    cumulative_output_tokens += int(repair_usage.get("output_tokens") or 0)
                    guidance_llm = completed_record.get("guidance") or {}
                    cumulative_guidance_time += float(guidance_llm.get("elapsed_sec") or 0)
                    guidance_usage = (guidance_llm.get("metrics") or {}).get("token_usage") or {}
                    cumulative_guidance_input_tokens += int(
                        guidance_usage.get("input_tokens") or 0
                    )
                    cumulative_guidance_output_tokens += int(
                        guidance_usage.get("output_tokens") or 0
                    )
                bucket = iteration_metrics.setdefault(
                    iteration,
                    {
                        "pass_rates": [],
                        "pass_at_1": [],
                        "repair_time": [],
                        "guidance_time": [],
                        "input_tokens": [],
                        "output_tokens": [],
                        "guidance_input_tokens": [],
                        "guidance_output_tokens": [],
                    },
                )
                bucket["pass_rates"].append(best_rate_so_far)
                bucket["pass_at_1"].append(float(solved_so_far))
                bucket["repair_time"].append(cumulative_repair_time)
                bucket["guidance_time"].append(cumulative_guidance_time)
                bucket["input_tokens"].append(float(cumulative_input_tokens))
                bucket["output_tokens"].append(float(cumulative_output_tokens))
                bucket["guidance_input_tokens"].append(
                    float(cumulative_guidance_input_tokens)
                )
                bucket["guidance_output_tokens"].append(
                    float(cumulative_guidance_output_tokens)
                )
            logger.result_status(bool(evaluation["pass_at_1"]), label="Pass@1")
            logger.kv(
                "Case result",
                {
                    "passed tests": f"{evaluation['passed_tests']}/{evaluation['total_tests']}",
                    "pass ratio": f"{evaluation['average_pass_rate']:.2%}",
                    "pass@1": evaluation["pass_at_1"],
                    "attempts used": len(attempt_records),
                },
            )
            record.update(
                {
                    "raw_response": repair.raw_response,
                    "sanitized_patch": repair.sanitized_code,
                    "llm": repair.__dict__,
                    "evaluation": evaluation,
                    "repair_attempts": attempt_records,
                    "attempts_used": len(attempt_records),
                    "initial_pass_rate": attempt_records[0]["evaluation"]["average_pass_rate"],
                    "wall_time_seconds": round(time.perf_counter() - started, 3),
                }
            )
            counts["pass_at_1"] += int(evaluation["pass_at_1"])
            pass_at_1.append(float(evaluation["pass_at_1"]))
            pass_rates.append(evaluation["average_pass_rate"])
            elapsed.append(record["wall_time_seconds"])
            repair_attempts_used.append(len(attempt_records))
            usage = (repair.metrics or {}).get("token_usage") or {}
            if isinstance(usage.get("input_tokens"), int):
                input_tokens.append(usage["input_tokens"])
            if isinstance(usage.get("output_tokens"), int):
                output_tokens.append(usage["output_tokens"])
        except Exception as exc:
            counts["errors"] += 1
            pass_at_1.append(0.0)
            pass_rates.append(0.0)
            elapsed.append(time.perf_counter() - started)
            repair_attempts_used.append(0)
            logger.error(f"{task_id}: {type(exc).__name__}: {exc}")
            record.update(
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_time_seconds": round(time.perf_counter() - started, 3),
                }
            )
        append_jsonl(record, result_path)
        if "evaluation" in record:
            evaluation = record["evaluation"]
            report_lines = [
                f"TASK: {task_id}\n",
                f"ENTRY POINT: {row.get('entry_point', '')}\n",
                f"PASS@1: {evaluation['pass_at_1']}\n",
                f"PASS RATIO: {evaluation['passed_tests']}/{evaluation['total_tests']} "
                f"({evaluation['average_pass_rate']:.2%})\n",
                f"ATTEMPTS USED: {record.get('attempts_used', 1)}\n",
                "GENERATED CODE:\n",
                f"{record.get('sanitized_patch', '')}\n",
                "TEST RESULTS:\n",
            ]
            for attempt in record.get("repair_attempts", []):
                attempt_evaluation = attempt["evaluation"]
                report_lines.append(
                    f"  ATTEMPT {attempt['attempt']}: "
                    f"{attempt_evaluation['passed_tests']}/"
                    f"{attempt_evaluation['total_tests']} "
                    f"({attempt_evaluation['average_pass_rate']:.2%})\n"
                )
            report_lines.append("\n")
            for test in evaluation["test_results"]:
                report_lines.append(
                    f"  [{test['status'].upper()}] assertion {test['index']}\n"
                )
                if test.get("output"):
                    report_lines.append(f"    {test['output'].replace(chr(10), chr(10) + '    ')}\n")
            report_lines.append("\n" + "=" * 80 + "\n\n")
            append_report(report_path, "".join(report_lines))
        else:
            append_report(
                report_path,
                f"TASK: {task_id}\nERROR: {record.get('error', 'unknown error')}\n\n"
                + "=" * 80
                + "\n\n",
            )
        processed += 1
        seen += 1
        current_pass_at_1 = mean(pass_at_1) if pass_at_1 else 0.0
        logger.info(
            f"Progress: {processed} case(s), "
            f"{counts['pass_at_1']}/{processed} passed, "
            f"cumulative pass@1={current_pass_at_1:.2%}"
        )
        print(
            f"{processed}: {row.get('task_id')} -> {record.get('evaluation', {}).get('pass_at_1', 'error')}",
            flush=True,
        )

    summary = {
        "dataset": display_path(args.dataset),
        "model": args.model,
        "timestamp": timestamp,
        "prompt_variant": args.prompt_variant,
        "conversation_mode": args.conversation_mode,
        "few_shot_count": len(reference_rows)
        if normalized_variant in {"few_shot", "cot", "patchpylot", "mu_fix"}
        else 0,
        "excluded_reference_tasks": sorted(reference_task_ids)
        if normalized_variant in {"few_shot", "cot", "patchpylot", "mu_fix"}
        else [],
        "repair_attempts": args.repair_attempts
        if normalized_variant in repair_variants and args.repair_mode == "repair"
        else 1,
        "repair_mode": args.repair_mode
        if normalized_variant in repair_variants
        else "not_applicable",
        "repair_guidance": guidance_mode
        if normalized_variant in repair_variants
        else "not_applicable",
        "guidance_model": guidance_config.model if guidance_config else None,
        "cases": processed,
        "pass_at_1": mean(pass_at_1) if pass_at_1 else 0.0,
        "average_pass_rate": mean(pass_rates) if pass_rates else 0.0,
        "average_input_tokens": mean(input_tokens) if input_tokens else None,
        "average_output_tokens": mean(output_tokens) if output_tokens else None,
        "average_wall_time_seconds": mean(elapsed) if elapsed else None,
        "eval_workers": args.eval_workers,
        "total_repair_attempts": sum(repair_attempts_used),
        "average_repair_attempts": mean(repair_attempts_used)
        if repair_attempts_used
        else None,
        "stagnation_events": stagnation_events,
        "iteration_metrics": [
            {
                "iteration": iteration,
                "cases": len(values["pass_rates"]),
                "average_pass_rate": mean(values["pass_rates"]),
                "pass_at_1": mean(values["pass_at_1"]),
                "average_repair_time_seconds": mean(values["repair_time"]),
                "average_guidance_time_seconds": mean(values["guidance_time"]),
                "average_input_tokens": mean(values["input_tokens"]),
                "average_output_tokens": mean(values["output_tokens"]),
                "average_guidance_input_tokens": mean(
                    values["guidance_input_tokens"]
                ),
                "average_guidance_output_tokens": mean(
                    values["guidance_output_tokens"]
                ),
            }
            for iteration, values in sorted(iteration_metrics.items())
        ],
        "counts": dict(counts),
        "results_path": display_path(result_path),
        "report_path": display_path(report_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.rule("Run complete")
    logger.kv(
        "Final results",
        {
            "cases": processed,
            "passed cases": f"{counts['pass_at_1']}/{processed}",
            "pass ratio": f"{summary['average_pass_rate']:.2%}",
            "pass@1": f"{summary['pass_at_1']:.2%}",
            "avg input tokens": summary["average_input_tokens"],
            "avg output tokens": summary["average_output_tokens"],
            "avg wall time": (
                f"{summary['average_wall_time_seconds']:.3f}s"
                if summary["average_wall_time_seconds"] is not None
                else "n/a"
            ),
            "total attempts": summary["total_repair_attempts"],
            "avg attempts/case": (
                f"{summary['average_repair_attempts']:.2f}"
                if summary["average_repair_attempts"] is not None
                else "n/a"
            ),
            "errors": counts["errors"],
            "results": display_path(result_path),
            "report": display_path(report_path),
        },
    )


if __name__ == "__main__":
    main()
