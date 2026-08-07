"""LangChain agent for the zero-shot PatchPylot Python baseline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from textwrap import indent
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from patchpylot.llm.client import LLMCallResult, LLMClient
from patchpylot.utils.prompt_renderer import render_prompt
from patchpylot.utils.sanitize import sanitize_code


@dataclass
class RepairResult:
    raw_response: str
    sanitized_code: str
    provider: str
    model: str
    elapsed_sec: float
    attempts: int
    error: str | None
    metrics: dict[str, Any] | None


class PythonRepairAgent:
    """Generate one Python repair using a reusable LLM client."""

    def __init__(
        self,
        client: LLMClient,
        prompt_variant: str = "stripped",
        conversational: bool = True,
    ) -> None:
        self.client = client
        self.prompt_variant = prompt_variant
        self.conversational = conversational
        self._conversation: list[Any] = []

    def reset_conversation(self) -> None:
        """Start a fresh conversation for the next benchmark task."""
        self._conversation.clear()

    def conversation_snapshot(self) -> list[dict[str, str]]:
        """Return the current LangChain conversation in a serializable form."""
        return [
            {
                "role": {"human": "user", "ai": "assistant"}.get(
                    message.type,
                    message.type,
                ),
                "content": str(message.content),
            }
            for message in self._conversation
        ]

    def repair(
        self,
        buggy: str,
        prompt: str = "",
        declaration: str = "",
        entry_point: str = "",
        understanding: str = "",
        few_shot_examples: str = "",
    ) -> RepairResult:
        return self._invoke(
            "repair/prompts/user_prompt.j2",
            buggy=buggy,
            prompt=prompt,
            declaration=declaration,
            entry_point=entry_point,
            understanding=understanding,
            few_shot_examples=few_shot_examples,
        )

    def repair_revision(
        self,
        current_code: str,
        prompt: str,
        feedback: str,
        declaration: str = "",
        entry_point: str = "",
        understanding: str = "",
        guidance: str = "",
        history: str = "",
        few_shot_examples: str = "",
    ) -> RepairResult:
        return self._invoke(
            "repair/prompts/repair_prompt.j2",
            current_code=_number_code(current_code),
            prompt=prompt,
            declaration=declaration,
            entry_point=entry_point,
            understanding=understanding,
            feedback=feedback,
            guidance=guidance,
            history=history,
            few_shot_examples=few_shot_examples,
        )

    def _invoke(self, user_template: str, **context: Any) -> RepairResult:
        system_prompt = render_prompt(
            "repair/prompts/system_prompt.j2",
            few_shot_examples=context.get("few_shot_examples", ""),
            prompt_variant=self.prompt_variant,
        )
        user_prompt = render_prompt(
            user_template,
            prompt_variant=self.prompt_variant,
            **context,
        )
        result: LLMCallResult = self.client.invoke(
            prompt=user_prompt,
            system=system_prompt,
            history=self._conversation if self.conversational else None,
        )
        if self.conversational:
            self._conversation.extend(
                (
                    HumanMessage(content=user_prompt),
                    AIMessage(content=result.text),
                )
            )
        target_name = _function_name(
            context.get("entry_point", ""),
            context.get("declaration", ""),
            context.get("prompt", ""),
        )
        sanitized = sanitize_code(
            result.text,
            ("```python", "```"),
            target_name=target_name,
        )
        nonempty_lines = [line for line in sanitized.splitlines() if line.strip()]
        if nonempty_lines and not nonempty_lines[0][0].isspace():
            sanitized = indent(sanitized, "    ", predicate=lambda line: bool(line.strip()))
        return RepairResult(
            raw_response=result.text,
            # The evaluator supplies the declaration separately; the
            # sanitizer extracts the body from the model's full replacement.
            sanitized_code=sanitized.strip("\n"),
            provider=result.provider,
            model=result.model,
            elapsed_sec=result.elapsed_sec,
            attempts=result.attempts,
            error=result.error,
            metrics=result.metrics,
        )


def _function_name(entry_point: str, declaration: str, prompt: str) -> str | None:
    """Use the benchmark entry point, never a helper or example name."""
    if entry_point.strip():
        return entry_point.strip()
    match = re.search(
        r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(",
        declaration,
        re.MULTILINE,
    )
    if match:
        return match.group(1)
    match = re.search(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", prompt, re.MULTILINE)
    return match.group(1) if match else None


def _number_code(code: str) -> str:
    """Use the same one-based line numbering shown to the guidance agent."""
    return "\n".join(
        f"{index:>4}: {line}"
        for index, line in enumerate(code.splitlines(), start=1)
    )
