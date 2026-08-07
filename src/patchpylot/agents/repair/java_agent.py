"""LLM repair agent for Java HumanEvalPack tasks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from patchpylot.llm.client import LLMCallResult, LLMClient
from patchpylot.utils.prompt_renderer import render_prompt

try:
    from tree_sitter import Language, Parser
    import tree_sitter_java
except ImportError:  # pragma: no cover - dependency is declared in pyproject.toml
    Language = None
    Parser = None
    tree_sitter_java = None


@dataclass
class JavaRepairResult:
    raw_response: str
    sanitized_code: str
    provider: str
    model: str
    elapsed_sec: float
    attempts: int
    error: str | None
    metrics: dict[str, Any] | None


class JavaRepairAgent:
    """Generate a corrected Java method body for a benchmark task."""

    def __init__(self, client: LLMClient, prompt_variant: str = "zero-shot") -> None:
        self.client = client
        self.prompt_variant = prompt_variant

    def repair(self, row: dict[str, Any], few_shot_examples: str = "") -> JavaRepairResult:
        prompt = render_prompt(
            "repair/prompts/java_user_prompt.j2",
            prompt_variant=self.prompt_variant,
            prompt=row.get("prompt") or row.get("instruction") or "",
            declaration=row.get("declaration", ""),
            entry_point=row.get("entry_point", ""),
            buggy=row.get("buggy_solution", ""),
            few_shot_examples=few_shot_examples,
        )
        system = render_prompt(
            "repair/prompts/java_system_prompt.j2",
            prompt_variant=self.prompt_variant,
            few_shot_examples=few_shot_examples,
        )
        result: LLMCallResult = self.client.invoke(prompt=prompt, system=system)
        sanitized, sanitize_error = _safe_sanitize(
            result.text, row.get("entry_point", ""), row.get("declaration", "")
        )
        return JavaRepairResult(
            raw_response=result.text,
            sanitized_code=sanitized,
            provider=result.provider,
            model=result.model,
            elapsed_sec=result.elapsed_sec,
            attempts=result.attempts,
            error=result.error or sanitize_error,
            metrics=result.metrics,
        )

    def repair_revision(
        self,
        row: dict[str, Any],
        current_code: str,
        feedback: str,
        guidance: str = "",
        few_shot_examples: str = "",
    ) -> JavaRepairResult:
        prompt = render_prompt(
            "repair/prompts/java_revision_user_prompt.j2",
            prompt_variant=self.prompt_variant,
            prompt=row.get("prompt") or row.get("instruction") or "",
            declaration=row.get("declaration", ""),
            entry_point=row.get("entry_point", ""),
            current_code=current_code,
            feedback=feedback,
            guidance=guidance,
            few_shot_examples=few_shot_examples,
        )
        system = render_prompt(
            "repair/prompts/java_system_prompt.j2",
            prompt_variant=self.prompt_variant,
            few_shot_examples=few_shot_examples,
        )
        result: LLMCallResult = self.client.invoke(prompt=prompt, system=system)
        sanitized, sanitize_error = _safe_sanitize(
            result.text, row.get("entry_point", ""), row.get("declaration", "")
        )
        return JavaRepairResult(
            raw_response=result.text,
            sanitized_code=sanitized,
            provider=result.provider,
            model=result.model,
            elapsed_sec=result.elapsed_sec,
            attempts=result.attempts,
            error=result.error or sanitize_error,
            metrics=result.metrics,
        )


def _safe_sanitize(response: str, entry_point: str, declaration: str) -> tuple[str, str | None]:
    try:
        return sanitize_java(response, entry_point, declaration), None
    except (ValueError, RuntimeError) as exc:
        return "", f"Java sanitizer failure: {exc}"


def sanitize_java(response: str, entry_point: str, declaration: str = "") -> str:
    """Extract a Java method body from a parsed Java AST."""
    blocks = re.findall(
        r"```(?:java|jav|plaintext|text)?[ \t]*\r?\n?(.*?)```",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )
    source = next((block for block in blocks if block.strip()), response).strip()
    source = re.sub(r"^```(?:java|jav|plaintext|text)?\s*", "", source, flags=re.I)
    source = re.sub(r"\s*```$", "", source).strip()

    if Parser is None or Language is None or tree_sitter_java is None:
        raise RuntimeError(
            "Java AST sanitization requires tree-sitter and tree-sitter-java"
        )

    declared_name = _declared_method_name(declaration)
    target_names = [name for name in (entry_point, declared_name) if name]
    candidates = [
        source,
        f"class Solution {{\n{source}\n}}",
        f"{declaration}\n{source}\n}}",
    ]
    parser = Parser(Language(tree_sitter_java.language()))
    for candidate in candidates:
        tree = parser.parse(candidate.encode("utf-8"))
        method_node = None
        for target_name in target_names:
            method_node = _find_method(tree.root_node, target_name)
            if method_node is not None:
                break
        if method_node is None:
            continue
        body_node = next(
            (child for child in method_node.named_children if child.type == "block"),
            None,
        )
        if body_node is None:
            continue
        body = candidate.encode("utf-8")[body_node.start_byte + 1 : body_node.end_byte - 1]
        return body.decode("utf-8").strip() + "\n}\n}"
    raise ValueError(
        f"Could not parse Java method entry point {entry_point!r} "
        f"or declared name {declared_name!r}"
    )


def _declared_method_name(declaration: str) -> str:
    match = re.search(
        r"\b(?:public|protected|private)\s+(?:static\s+)?(?:[\w<>?,.\[\]]+)\s+([A-Za-z_]\w*)\s*\(",
        declaration,
    )
    return match.group(1) if match else ""


def _find_method(node: Any, entry_point: str) -> Any | None:
    if node.type == "method_declaration":
        for child in node.named_children:
            if child.type == "identifier" and child.text.decode() == entry_point:
                return node
    for child in node.named_children:
        found = _find_method(child, entry_point)
        if found is not None:
            return found
    return None
