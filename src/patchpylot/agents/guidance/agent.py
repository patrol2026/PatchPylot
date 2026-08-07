"""Separate LLM agent for diagnosing failed repair attempts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from patchpylot.llm.client import LLMCallResult, LLMClient
from patchpylot.utils.prompt_renderer import render_prompt


@dataclass
class GuidanceResult:
    """One guidance-agent response and its execution metadata."""

    raw_response: str
    provider: str
    model: str
    elapsed_sec: float
    attempts: int
    error: str | None
    metrics: dict[str, Any] | None


class RepairGuidanceAgent:
    """Diagnose a failed candidate and state a general repair strategy."""

    def __init__(self, client: LLMClient, mode: str = "patchpylot") -> None:
        self.client = client
        self.mode = mode

    def guide(
        self,
        problem: str,
        declaration: str,
        current_code: str,
        feedback: str,
        history: str = "",
        understanding: str = "",
        language: str = "python",
    ) -> GuidanceResult:
        numbered_code = "\n".join(
            f"{index:>4}: {line}"
            for index, line in enumerate(current_code.splitlines(), start=1)
        )
        user_template = {
            "self_repair": "guidance/prompts/self_repair_user_prompt.j2",
            "mu_fix": "guidance/prompts/mufix_feedback_user_prompt.j2",
        }.get(self.mode, "guidance/prompts/user_prompt.j2")
        if language == "java" and self.mode not in {"self_repair", "mu_fix"}:
            user_template = "guidance/prompts/java_user_prompt.j2"
        if language == "javascript" and self.mode not in {"self_repair", "mu_fix"}:
            user_template = "guidance/prompts/javascript_user_prompt.j2"
        user_prompt = render_prompt(
            user_template,
            problem=problem,
            declaration=declaration,
            current_code=numbered_code,
            feedback=feedback,
            history=history,
            understanding=understanding,
        )
        system_template = {
            "self_repair": "guidance/prompts/self_repair_system_prompt.j2",
            "mu_fix": "guidance/prompts/mufix_feedback_system_prompt.j2",
        }.get(self.mode, "guidance/prompts/system_prompt.j2")
        if language == "java" and self.mode not in {"self_repair", "mu_fix"}:
            system_template = "guidance/prompts/java_system_prompt.j2"
        if language == "javascript" and self.mode not in {"self_repair", "mu_fix"}:
            system_template = "guidance/prompts/javascript_system_prompt.j2"
        system_prompt = render_prompt(system_template)
        result: LLMCallResult = self.client.invoke(
            prompt=user_prompt,
            system=system_prompt,
        )
        return GuidanceResult(
            raw_response=result.text,
            provider=result.provider,
            model=result.model,
            elapsed_sec=result.elapsed_sec,
            attempts=result.attempts,
            error=result.error,
            metrics=result.metrics,
        )

    def understand(
        self,
        problem: str,
        declaration: str,
        test: str,
    ) -> GuidanceResult:
        """Generate µFiX-style specification understanding before coding."""
        user_prompt = render_prompt(
            "guidance/prompts/mufix_understanding_user_prompt.j2",
            problem=problem,
            declaration=declaration,
            test=test,
        )
        system_prompt = render_prompt(
            "guidance/prompts/mufix_understanding_system_prompt.j2"
        )
        result = self.client.invoke(prompt=user_prompt, system=system_prompt)
        return GuidanceResult(
            raw_response=result.text,
            provider=result.provider,
            model=result.model,
            elapsed_sec=result.elapsed_sec,
            attempts=result.attempts,
            error=result.error,
            metrics=result.metrics,
        )
