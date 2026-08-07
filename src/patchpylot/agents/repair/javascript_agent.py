"""LLM repair agent for JavaScript HumanEvalPack tasks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from patchpylot.llm.client import LLMCallResult, LLMClient
from patchpylot.utils.prompt_renderer import render_prompt

from tree_sitter import Language, Parser
import tree_sitter_javascript


@dataclass
class JavaScriptRepairResult:
    raw_response: str
    sanitized_code: str
    provider: str
    model: str
    elapsed_sec: float
    attempts: int
    error: str | None
    metrics: dict[str, Any] | None


class JavaScriptRepairAgent:
    def __init__(self, client: LLMClient, prompt_variant: str = "zero-shot") -> None:
        self.client = client
        self.prompt_variant = prompt_variant

    def _invoke(self, template: str, **context: Any) -> JavaScriptRepairResult:
        prompt = render_prompt(template, prompt_variant=self.prompt_variant, **context)
        system = render_prompt(
            "repair/prompts/javascript_system_prompt.j2",
            prompt_variant=self.prompt_variant,
            few_shot_examples=context.get("few_shot_examples", ""),
        )
        result: LLMCallResult = self.client.invoke(prompt=prompt, system=system)
        sanitized, sanitize_error = _safe_sanitize(
            result.text, context.get("entry_point", ""), context.get("declaration", "")
        )
        return JavaScriptRepairResult(
            raw_response=result.text,
            sanitized_code=sanitized,
            provider=result.provider,
            model=result.model,
            elapsed_sec=result.elapsed_sec,
            attempts=result.attempts,
            error=result.error or sanitize_error,
            metrics=result.metrics,
        )

    def repair(self, row: dict[str, Any], few_shot_examples: str = "") -> JavaScriptRepairResult:
        return self._invoke(
            "repair/prompts/javascript_user_prompt.j2",
            prompt=row.get("prompt") or row.get("instruction") or "",
            declaration=row.get("declaration", ""),
            entry_point=row.get("entry_point", ""),
            buggy=row.get("buggy_solution", ""),
            few_shot_examples=few_shot_examples,
        )

    def repair_revision(
        self, row: dict[str, Any], current_code: str, feedback: str,
        guidance: str = "", few_shot_examples: str = "",
    ) -> JavaScriptRepairResult:
        return self._invoke(
            "repair/prompts/javascript_revision_user_prompt.j2",
            prompt=row.get("prompt") or row.get("instruction") or "",
            declaration=row.get("declaration", ""),
            entry_point=row.get("entry_point", ""),
            current_code=current_code,
            feedback=feedback,
            guidance=guidance,
            few_shot_examples=few_shot_examples,
        )


def sanitize_javascript(response: str, entry_point: str, declaration: str = "") -> str:
    blocks = re.findall(
        r"```(?:javascript|js|jsx|plaintext|text)?[ \t]*\r?\n?(.*?)```",
        response, flags=re.IGNORECASE | re.DOTALL,
    )
    source = next((block for block in blocks if block.strip()), response).strip()
    source = re.sub(r"^```(?:javascript|js|jsx|plaintext|text)?\s*", "", source, flags=re.I)
    source = re.sub(r"\s*```$", "", source).strip()
    parser = Parser(Language(tree_sitter_javascript.language()))
    candidates = [source, f"{declaration}\n{source}\n}}"]
    for candidate in candidates:
        tree = parser.parse(candidate.encode("utf-8"))
        arrow = _find_arrow(tree.root_node, entry_point)
        if arrow is None:
            continue
        body = next((child for child in arrow.named_children if child.type == "statement_block"), None)
        if body is None:
            continue
        encoded = candidate.encode("utf-8")
        return encoded[body.start_byte + 1 : body.end_byte - 1].decode("utf-8").strip() + "\n}"
    raise ValueError(f"Could not parse a JavaScript function named {entry_point!r}")


def _safe_sanitize(response: str, entry_point: str, declaration: str) -> tuple[str, str | None]:
    try:
        return sanitize_javascript(response, entry_point, declaration), None
    except (ValueError, RuntimeError) as exc:
        return "", f"JavaScript sanitizer failure: {exc}"


def _find_arrow(node: Any, entry_point: str) -> Any | None:
    if node.type == "variable_declarator":
        name = node.child_by_field_name("name")
        value = node.child_by_field_name("value")
        if name is not None and name.text.decode() == entry_point and value is not None:
            if value.type == "arrow_function":
                return value
    for child in node.named_children:
        found = _find_arrow(child, entry_point)
        if found is not None:
            return found
    return None
