"""Provider-agnostic LLM client skeleton with structured validation and retry hooks."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMClientError(Exception):
    """Base exception for LLM client failures."""


class LLMTransportError(LLMClientError):
    """Raised on retryable network, timeout, or upstream HTTP failures."""


class LLMSchemaValidationError(LLMClientError):
    """Raised when model output fails JSON parsing or Pydantic schema validation."""

    def __init__(
        self,
        message: str,
        *,
        raw_output: str,
        validation_error: ValidationError | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.validation_error = validation_error


@dataclass(frozen=True, slots=True)
class LLMSettings:
    """Runtime configuration loaded from environment variables (never hardcoded)."""

    provider: str = "ollama"
    api_key: str | None = None
    model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"
    timeout_seconds: float = 30.0
    max_retries: int = 3
    base_backoff_seconds: float = 0.5

    @classmethod
    def from_env(cls) -> LLMSettings:
        """Load LLM client settings from environment variables."""
        api_key = os.getenv("LLM_API_KEY") or None
        return cls(
            provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
            api_key=api_key,
            model=os.getenv("LLM_MODEL", "llama3.1").strip(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        )


@dataclass(frozen=True, slots=True)
class RetryContext:
    """Metadata passed to retry hooks before waiting and re-attempting."""

    attempt: int
    max_retries: int
    reason: str
    error: Exception
    delay_seconds: float


RetryHook = Callable[[RetryContext], None]


class LLMClient:
    """Provider-agnostic async client skeleton enforcing Pydantic v2 output contracts."""

    def __init__(
        self,
        settings: LLMSettings | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
        on_retry: RetryHook | None = None,
    ) -> None:
        self.settings = settings or LLMSettings.from_env()
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(timeout=self.settings.timeout_seconds)
        self._on_retry = on_retry

    @classmethod
    def from_env(cls, *, on_retry: RetryHook | None = None) -> LLMClient:
        """Instantiate a client using environment-provided configuration."""
        return cls(settings=LLMSettings.from_env(), on_retry=on_retry)

    async def aclose(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            await self._http.aclose()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def complete_json(
        self,
        *,
        prompt: str,
        schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        """Request structured JSON output matching `schema` with bounded retries.

        Retries handle both transport errors (with exponential backoff) and
        schema validation errors (by appending concise repair feedback to the
        prompt for the next attempt).
        """
        json_schema = schema.model_json_schema()
        current_prompt = prompt
        last_error: Exception | None = None

        for attempt in range(1, self.settings.max_retries + 1):
            raw_output = ""
            try:
                raw_output = await self._invoke_provider(
                    prompt=current_prompt,
                    json_schema=json_schema,
                    system_prompt=system_prompt,
                )
                return schema.model_validate_json(raw_output)
            except (LLMTransportError, httpx.HTTPError) as exc:
                last_error = exc
                if attempt >= self.settings.max_retries:
                    raise LLMTransportError(
                        f"LLM transport failed after {attempt} attempt(s): {exc}"
                    ) from exc
                delay = self._compute_backoff(attempt)
                self._emit_retry(
                    RetryContext(
                        attempt=attempt,
                        max_retries=self.settings.max_retries,
                        reason="transport_error",
                        error=exc,
                        delay_seconds=delay,
                    )
                )
                await asyncio.sleep(delay)
            except ValidationError as exc:
                last_error = exc
                if attempt >= self.settings.max_retries:
                    raise LLMSchemaValidationError(
                        f"LLM output failed {schema.__name__} validation after {attempt} attempt(s)",
                        raw_output=raw_output,
                        validation_error=exc,
                    ) from exc
                delay = self._compute_backoff(attempt)
                self._emit_retry(
                    RetryContext(
                        attempt=attempt,
                        max_retries=self.settings.max_retries,
                        reason="schema_validation_error",
                        error=exc,
                        delay_seconds=delay,
                    )
                )
                current_prompt = self._build_repair_prompt(prompt=prompt, error=exc)
                await asyncio.sleep(delay)

        raise LLMClientError(f"Exhausted retries without a valid response: {last_error}")

    async def _invoke_provider(
        self,
        *,
        prompt: str,
        json_schema: dict[str, Any],
        system_prompt: str | None = None,
    ) -> str:
        """Dispatch a structured generation call to the configured provider.

        Subclasses or tests can override this method to plug in provider SDKs
        or deterministic fixtures without changing retry/validation logic.
        """
        provider = self.settings.provider

        if provider == "ollama":
            return await self._invoke_ollama(
                prompt=prompt,
                json_schema=json_schema,
                system_prompt=system_prompt,
            )

        if provider in {"openai", "anthropic", "gemini"}:
            if not self.settings.api_key:
                raise LLMClientError(
                    f"LLM_API_KEY must be set in the environment for provider '{provider}'"
                )
            raise NotImplementedError(
                f"Provider adapter for '{provider}' is not implemented yet. "
                "Add HTTP/SDK integration in LLMClient._invoke_provider."
            )

        raise ValueError(f"Unsupported LLM_PROVIDER: '{provider}'")

    async def _invoke_ollama(
        self,
        *,
        prompt: str,
        json_schema: dict[str, Any],
        system_prompt: str | None = None,
    ) -> str:
        """Skeleton adapter for Ollama's `/api/chat` structured output endpoint."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await self._http.post(
            f"{self.settings.ollama_base_url}/api/chat",
            json={
                "model": self.settings.model,
                "messages": messages,
                "format": json_schema,
                "stream": False,
            },
        )
        if response.status_code >= 500 or response.status_code == 429:
            raise LLMTransportError(f"Ollama returned retryable status {response.status_code}")
        response.raise_for_status()

        payload = response.json()
        content = payload.get("message", {}).get("content")
        if not isinstance(content, str):
            raise LLMTransportError("Ollama response did not contain string message content")
        return content

    def _compute_backoff(self, attempt: int) -> float:
        return self.settings.base_backoff_seconds * (2 ** (attempt - 1))

    def _emit_retry(self, context: RetryContext) -> None:
        if self._on_retry is not None:
            self._on_retry(context)

    @staticmethod
    def _build_repair_prompt(*, prompt: str, error: ValidationError) -> str:
        error_summary = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in error.errors()[:5]
        )
        return (
            f"{prompt}\n\n"
            "Your previous response did not match the required JSON schema. "
            f"Fix these validation errors and return ONLY valid JSON: {error_summary}"
        )
