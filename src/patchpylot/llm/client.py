from __future__ import annotations

import os
import signal
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import logging
from collections.abc import Mapping, Sequence
from typing import Generic, Literal, TypeVar, cast

from dotenv import load_dotenv
from pydantic import BaseModel

from patchpylot.llm.callbacks.metrics import LLMRunMetrics, invoke_with_metrics

load_dotenv()


LOGGER = logging.getLogger(__name__)
DEFAULT_REASONING_LEVEL = "low"
DEFAULT_TEMPERATURE = 0.8
DEFAULT_LLM_TIMEOUT = 300


@contextmanager
def _wall_clock_timeout(seconds: int):
    """Enforce a total deadline around synchronous provider generation."""
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def raise_timeout(_signum, _frame):
        raise TimeoutError(f"LLM call exceeded {seconds}s wall-clock timeout")

    previous_handler = signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
DEFAULT_MAX_OUTPUT_TOKENS = 12288


def _raw_response(response):
    """Return the provider message from an include_raw structured response."""
    if isinstance(response, dict) and "raw" in response:
        return response["raw"]
    return response


def _response_stop_reason(response) -> str | None:
    raw = _raw_response(response)
    for attribute in ("response_metadata", "additional_kwargs"):
        metadata = getattr(raw, attribute, None)
        if not isinstance(metadata, Mapping):
            continue
        for key in ("stop_reason", "finish_reason", "done_reason", "termination_reason"):
            value = metadata.get(key)
            if value is not None:
                return str(value)
    return None


def _response_content(response) -> str:
    raw = _raw_response(response)
    content = getattr(raw, "content", raw)
    return str(content).strip()


LLMProvider = Literal[
    "openai",
    "openrouter",
    "ollama",
    "minsky",
    "anthropic",
]
LLMOutputFormat = Literal["tags", "structured"]

StructuredOutputT = TypeVar(
    "StructuredOutputT",
    bound=BaseModel,
)


# TODO: Add the default model names for the remaining providers.
DEFAULT_MODELS: dict[LLMProvider, str] = {
    "openai": "",
    "openrouter": "",
    "ollama": "qwen3-coder:30b",
    "minsky": "",
    "anthropic": "",
}


@dataclass
class LLMConfig:
    provider: LLMProvider = "ollama"
    model: str | None = None
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout: int = DEFAULT_LLM_TIMEOUT
    # Keep reasoning concise so structured-output calls leave room for JSON.
    reasoning_level: Literal["off", "low", "medium", "high"] = DEFAULT_REASONING_LEVEL
    output_format: LLMOutputFormat = "tags"

    # Number of additional attempts after the first failed call.
    # max_retries=0 means one total attempt.
    # max_retries=1 means at most two total attempts.
    max_retries: int = 1


@dataclass
class LLMCallResult:
    text: str
    provider: str
    model: str
    elapsed_sec: float
    attempts: int
    error: str | None = None
    metrics: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StructuredLLMCallResult(Generic[StructuredOutputT]):
    output: StructuredOutputT | None
    provider: str
    model: str
    elapsed_sec: float
    attempts: int
    error: str | None = None
    metrics: dict | None = None

    def to_dict(self) -> dict:
        return {
            "output": (self.output.model_dump() if self.output is not None else None),
            "provider": self.provider,
            "model": self.model,
            "elapsed_sec": self.elapsed_sec,
            "attempts": self.attempts,
            "error": self.error,
            "metrics": self.metrics,
        }


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)

    if not value:
        return default

    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)

    if not value:
        return default

    try:
        return float(value)
    except ValueError:
        return default


def load_llm_config(
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    output_format: str | None = None,
    temperature: float | None = None,
) -> LLMConfig:
    selected_provider_raw = provider or os.getenv("LLM_PROVIDER") or "ollama"

    if selected_provider_raw not in DEFAULT_MODELS:
        raise ValueError(
            f"Unsupported LLM provider: {selected_provider_raw}. "
            f"Supported providers: {', '.join(DEFAULT_MODELS)}"
        )

    selected_provider = cast(
        LLMProvider,
        selected_provider_raw,
    )

    selected_model = (
        model
        or os.getenv(f"{selected_provider.upper()}_MODEL")
        or os.getenv("LLM_MODEL")
        or DEFAULT_MODELS[selected_provider]
    )

    if not selected_model:
        raise ValueError(
            f"No model configured for provider "
            f"{selected_provider!r}. Pass a model explicitly, "
            f"set {selected_provider.upper()}_MODEL, or update "
            "DEFAULT_MODELS."
        )

    selected_max_tokens = (
        max_tokens
        if max_tokens is not None
        else _env_int(
            "LLM_MAX_OUTPUT_TOKENS",
            DEFAULT_MAX_OUTPUT_TOKENS,
        )
    )

    reasoning_level = os.getenv(
        "LLM_REASONING_LEVEL",
        DEFAULT_REASONING_LEVEL,
    ).lower()
    if reasoning_level not in {"off", "low", "medium", "high"}:
        raise ValueError(
            "LLM_REASONING_LEVEL must be one of: off, low, medium, high"
        )

    selected_output_format = (
        output_format or os.getenv("LLM_OUTPUT_FORMAT") or "tags"
    ).lower()
    if selected_output_format not in {"tags", "structured"}:
        raise ValueError("LLM_OUTPUT_FORMAT must be one of: tags, structured")

    return LLMConfig(
        provider=selected_provider,
        model=selected_model,
        temperature=(
            temperature if temperature is not None else _env_float(
                "LLM_TEMPERATURE", DEFAULT_TEMPERATURE
            )
        ),
        max_tokens=selected_max_tokens,
        timeout=_env_int(
            "LLM_TIMEOUT",
            DEFAULT_LLM_TIMEOUT,
        ),
        reasoning_level=cast(
            Literal["off", "low", "medium", "high"],
            reasoning_level,
        ),
        output_format=cast(LLMOutputFormat, selected_output_format),
        max_retries=_env_int(
            "LLM_MAX_RETRIES",
            1,
        ),
    )


def load_guidance_config(
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> LLMConfig:
    """Load the guidance agent's independent configuration.

    Guidance defaults to the repair model, but can be separated through
    ``GUIDANCE_MODEL`` and the optional CLI arguments without changing the
    repair model configuration.
    """
    return load_llm_config(
        provider=provider or os.getenv("GUIDANCE_PROVIDER"),
        model=model or os.getenv("GUIDANCE_MODEL"),
        max_tokens=(
            max_tokens
            if max_tokens is not None
            else _env_int("GUIDANCE_MAX_OUTPUT_TOKENS", 512)
        ),
        temperature=(
            temperature
            if temperature is not None
            else _env_float("GUIDANCE_TEMPERATURE", 0.0)
        ),
    )


class LLMClient:
    """
    Bounded provider-independent LLM wrapper.

    Design rules:
    - no unbounded retry loops;
    - no provider-specific logic inside agents;
    - raw text and structured output are both supported;
    - retries are controlled by LLMConfig;
    - prompt rendering and dataset validation happen outside this class.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
    ) -> None:
        self.config = config or load_llm_config()
        self.llm = self._build_model()

    @property
    def model_name(self) -> str:
        return self.config.model or DEFAULT_MODELS[self.config.provider]

    @property
    def max_attempts(self) -> int:
        return max(
            1,
            self.config.max_retries + 1,
        )

    def _build_model(self):
        provider = self.config.provider
        model = self.model_name

        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                reasoning_effort=(
                    None
                    if self.config.reasoning_level == "off"
                    else self.config.reasoning_level
                ),
                timeout=self.config.timeout,
                # Retries are handled by this wrapper.
                max_retries=0,
            )

        if provider == "openrouter":
            from langchain_openai import ChatOpenAI

            api_key = os.getenv("OPENROUTER_API_KEY")

            if not api_key:
                raise ValueError("OPENROUTER_API_KEY is not set.")

            default_headers = {}

            site_url = os.getenv("OPENROUTER_SITE_URL")
            site_name = os.getenv("OPENROUTER_SITE_NAME")

            if site_url:
                default_headers["HTTP-Referer"] = site_url

            if site_name:
                default_headers["X-OpenRouter-Title"] = site_name

            return ChatOpenAI(
                model=model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                reasoning_effort=(
                    None
                    if self.config.reasoning_level == "off"
                    else self.config.reasoning_level
                ),
                timeout=self.config.timeout,
                max_retries=0,
                api_key=api_key,
                base_url=os.getenv(
                    "OPENROUTER_BASE_URL",
                    "https://openrouter.ai/api/v1",
                ),
                default_headers=default_headers,
            )

        if provider == "ollama":
            from langchain_ollama import ChatOllama

            return ChatOllama(
                model=model,
                temperature=self.config.temperature,
                num_predict=self.config.max_tokens,
                # qwen3-style Ollama models expose thinking as a boolean.
                # Disable it for low/off so thoughts cannot contaminate JSON.
                think=self.config.reasoning_level not in {"off", "low"},
                # ChatOllama does not expose a top-level timeout. Pass it to
                # the underlying synchronous httpx client instead.
                sync_client_kwargs={"timeout": self.config.timeout},
                base_url=os.getenv(
                    "OLLAMA_BASE_URL",
                    "http://localhost:11434",
                ),
            )

        if provider == "minsky":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout=self.config.timeout,
                max_retries=0,
                api_key=os.getenv(
                    "MINSKY_API_KEY",
                    "EMPTY",
                ),
                base_url=os.getenv(
                    "MINSKY_BASE_URL",
                    "http://127.0.0.1:8001/v1",
                ),
            )

        if provider == "anthropic":
            from langchain_anthropic import (
                ChatAnthropic,
            )

            return ChatAnthropic(
                model=model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout=self.config.timeout,
                max_retries=0,
            )

        raise ValueError(f"Unsupported provider: {provider}")

    @staticmethod
    def _build_messages(
        prompt: str,
        system: str | None = None,
        history: Sequence[Any] | None = None,
    ):
        from langchain_core.messages import (
            HumanMessage,
            SystemMessage,
        )

        messages = []

        if system:
            messages.append(SystemMessage(content=system))

        messages.extend(history or ())

        messages.append(HumanMessage(content=prompt))

        return messages

    def invoke(
        self,
        prompt: str,
        system: str | None = None,
        history: Sequence[Any] | None = None,
    ) -> LLMCallResult:
        """
        Invoke the model and return raw text.

        Prompt validation and empty-input checks should be
        performed by the caller or dataset runner.
        """
        messages = self._build_messages(
            prompt=prompt,
            system=system,
            history=history,
        )

        started = time.perf_counter()
        last_error: str | None = None

        for attempt in range(
            1,
            self.max_attempts + 1,
        ):
            metrics = LLMRunMetrics()
            try:
                with _wall_clock_timeout(self.config.timeout):
                    response, metrics = invoke_with_metrics(
                        self.llm, messages, metrics
                    )

                content = getattr(
                    response,
                    "content",
                    response,
                )

                return LLMCallResult(
                    text=str(content).strip(),
                    provider=self.config.provider,
                    model=self.model_name,
                    elapsed_sec=round(
                        time.perf_counter() - started,
                        3,
                    ),
                    attempts=attempt,
                    metrics=metrics.as_dict(),
                )

            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

        return LLMCallResult(
            text="",
            provider=self.config.provider,
            model=self.model_name,
            elapsed_sec=round(
                time.perf_counter() - started,
                3,
            ),
            attempts=self.max_attempts,
            error=last_error,
            metrics=metrics.as_dict() if "metrics" in locals() else None,
        )

    def invoke_structured(
        self,
        prompt: str,
        response_schema: type[StructuredOutputT],
        system: str | None = None,
    ) -> StructuredLLMCallResult[StructuredOutputT]:
        """
        Invoke the model with a Pydantic response schema.

        LangChain requests structured output from the provider.
        The returned value is validated against response_schema.
        """
        messages = self._build_messages(
            prompt=prompt,
            system=system,
        )

        structured_llm = self.llm.with_structured_output(
            response_schema,
            method="json_schema",
            include_raw=True,
        )

        started = time.perf_counter()
        last_error: str | None = None
        last_metrics: dict | None = None
        prompt_chars = len(prompt) + len(system or "")

        for attempt in range(
            1,
            self.max_attempts + 1,
        ):
            metrics = LLMRunMetrics()
            stop_reason: str | None = None
            try:
                response, metrics = invoke_with_metrics(
                    structured_llm, messages, metrics
                )
                last_metrics = metrics.as_dict()
                stop_reason = _response_stop_reason(response)
                raw_content = _response_content(response)

                # include_raw=True returns {raw, parsed, parsing_error}.
                # Preserve the raw provider response when parsing fails.
                if isinstance(response, dict) and "parsed" in response:
                    parsing_error = response.get("parsing_error")
                    if parsing_error is not None:
                        usage = (last_metrics or {}).get("token_usage") or {}
                        stop_reason_lower = (stop_reason or "").lower()
                        if stop_reason_lower in {
                            "length",
                            "max_tokens",
                            "token_limit",
                            "context_length",
                        }:
                            diagnosis = "possible_context_or_output_limit"
                        elif not raw_content:
                            diagnosis = "empty_provider_response"
                        else:
                            diagnosis = "invalid_structured_output"
                        raise ValueError(
                            "Structured output parsing failed: "
                            f"diagnosis={diagnosis}; stop_reason={stop_reason!r}; "
                            f"prompt_chars={prompt_chars}; "
                            f"max_output_tokens={self.config.max_tokens}; "
                            f"token_usage={usage}; raw output={raw_content!r}; "
                            f"parser_error={parsing_error}"
                        ) from parsing_error
                    response = response["parsed"]

                if isinstance(response, response_schema):
                    output = response
                else:
                    output = response_schema.model_validate(response)

                return StructuredLLMCallResult(
                    output=output,
                    provider=self.config.provider,
                    model=self.model_name,
                    elapsed_sec=round(
                        time.perf_counter() - started,
                        3,
                    ),
                    attempts=attempt,
                    metrics=metrics.as_dict(),
                )

            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc!r}"
                attempt_metrics = metrics.as_dict()
                LOGGER.warning(
                    "Structured LLM call failed (attempt %s/%s, provider=%s, model=%s, "
                    "stop_reason=%r, prompt_chars=%s, "
                    "max_output_tokens=%s, token_usage=%s): %s",
                    attempt,
                    self.max_attempts,
                    self.config.provider,
                    self.model_name,
                    stop_reason,
                    prompt_chars,
                    self.config.max_tokens,
                    attempt_metrics.get("token_usage"),
                    last_error,
                )

        return StructuredLLMCallResult(
            output=None,
            provider=self.config.provider,
            model=self.model_name,
            elapsed_sec=round(
                time.perf_counter() - started,
                3,
            ),
            attempts=self.max_attempts,
            error=last_error,
            metrics=last_metrics,
        )

    def invoke_tagged(
        self,
        prompt: str,
        response_schema: type[StructuredOutputT],
        system: str | None = None,
    ) -> StructuredLLMCallResult[StructuredOutputT]:
        """Invoke raw text and validate the lightweight tag-based contract."""
        from metamorphic.agents.generator.schema.tags import parse_tagged_output

        tagged_system = (system or "") + (
            "\n\nReturn only the required tagged output format. Do not use Markdown fences."
        )
        messages = self._build_messages(prompt=prompt, system=tagged_system)
        started = time.perf_counter()
        metrics_handler = LLMRunMetrics()
        try:
            with _wall_clock_timeout(self.config.timeout):
                response, metrics_handler = invoke_with_metrics(
                    self.llm, messages, metrics_handler
                )
            raw_text = _response_content(response)
        except Exception as exc:
            return StructuredLLMCallResult(
                output=None, provider=self.config.provider, model=self.model_name,
                elapsed_sec=round(time.perf_counter() - started, 3), attempts=1,
                error=f"{type(exc).__name__}: {exc!r}",
                metrics=metrics_handler.as_dict(),
            )
        try:
            output = parse_tagged_output(raw_text)
        except Exception as exc:
            return StructuredLLMCallResult(
                output=None, provider=self.config.provider, model=self.model_name,
                elapsed_sec=round(time.perf_counter() - started, 3), attempts=1,
                error=(
                    f"{type(exc).__name__}: {exc}; "
                    f"raw output={raw_text!r}"
                ), metrics=metrics_handler.as_dict(),
            )
        return StructuredLLMCallResult(
            output=cast(StructuredOutputT, output), provider=self.config.provider,
            model=self.model_name, elapsed_sec=round(time.perf_counter() - started, 3),
            attempts=1, metrics=metrics_handler.as_dict(),
        )


def ask_llm(
    prompt: str,
    system: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
) -> LLMCallResult:
    """
    Convenience function for a single raw-text invocation.

    For repeated dataset calls, construct one LLMClient and reuse
    it instead of calling this function for every row.
    """
    config = load_llm_config(
        provider=provider,
        model=model,
        max_tokens=max_tokens,
    )

    client = LLMClient(config)

    return client.invoke(
        prompt=prompt,
        system=system,
    )


def ask_llm_structured(
    prompt: str,
    response_schema: type[StructuredOutputT],
    system: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
) -> StructuredLLMCallResult[StructuredOutputT]:
    """
    Convenience function for one structured invocation.

    For dataset processing, construct and reuse one LLMClient.
    """
    config = load_llm_config(
        provider=provider,
        model=model,
        max_tokens=max_tokens,
    )

    client = LLMClient(config)

    return client.invoke_structured(
        prompt=prompt,
        system=system,
        response_schema=response_schema,
    )
