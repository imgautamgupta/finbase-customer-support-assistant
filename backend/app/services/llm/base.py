"""LLM provider abstraction for Phase 6 grounded answer generation.

Providers must never be called when configuration is missing. API keys are read
from Settings/environment only. This module contains no hardcoded credentials.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Settings


class LLMError(RuntimeError):
    """Base class for provider failures."""


class LLMConfigurationError(LLMError):
    """Raised when provider configuration is missing or invalid."""


class LLMProviderUnavailableError(LLMError):
    """Raised when a configured provider cannot be used."""


class LLMTimeoutError(LLMProviderUnavailableError):
    """Raised when the provider times out."""


class LLMResponseFormatError(LLMError):
    """Raised when provider output is missing required fields."""


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    raw: dict[str, Any] | None = None


class LLMProvider(Protocol):
    name: str

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse: ...


class DisabledLLMProvider:
    name = "none"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        raise LLMConfigurationError(
            "No LLM provider is configured. Set LLM_PROVIDER and required model/key/base URL settings to enable grounded answer generation."
        )


class OpenAICompatibleProvider:
    """Minimal OpenAI-compatible chat completions client (stdlib only).

    Works with providers exposing POST {base_url}/chat/completions (or a full
    endpoint URL) using Bearer API key auth. Suitable for free-tier/local
    OpenAI-compatible endpoints when configured by the user.
    """

    name = "openai_compatible"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model.strip()
        self.api_key = settings.llm_api_key.strip()
        self.base_url = settings.llm_base_url.strip().rstrip("/")
        self.timeout = float(settings.llm_timeout_seconds)
        self.temperature = float(settings.llm_temperature)
        self.max_tokens = int(settings.llm_max_tokens)
        if not self.model or not self.api_key or not self.base_url:
            raise LLMConfigurationError(
                "openai_compatible provider requires LLM_MODEL, LLM_API_KEY and LLM_BASE_URL."
            )

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return self.base_url + "/chat/completions"
        return self.base_url + "/v1/chat/completions"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except TimeoutError as exc:
            raise LLMTimeoutError("LLM provider request timed out.") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            raise LLMProviderUnavailableError(
                f"LLM provider returned HTTP {exc.code}."
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise LLMTimeoutError("LLM provider request timed out.") from exc
            raise LLMProviderUnavailableError("LLM provider is unavailable.") from exc
        except Exception as exc:
            raise LLMProviderUnavailableError("LLM provider request failed.") from exc

        try:
            text = raw["choices"][0]["message"]["content"]
        except Exception as exc:
            raise LLMResponseFormatError("LLM provider returned an invalid response format.") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMResponseFormatError("LLM provider returned an empty response.")
        return LLMResponse(text=text.strip(), provider=self.name, model=self.model, raw=raw if isinstance(raw, dict) else None)


class OllamaProvider:
    """Minimal Ollama /api/chat client (stdlib only, local by default)."""

    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = settings.llm_model.strip()
        self.base_url = (settings.llm_base_url.strip() or "http://127.0.0.1:11434").rstrip("/")
        self.timeout = float(settings.llm_timeout_seconds)
        self.temperature = float(settings.llm_temperature)
        self.max_tokens = int(settings.llm_max_tokens)
        if not self.model:
            raise LLMConfigurationError("ollama provider requires LLM_MODEL.")

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/api/chat"):
            return self.base_url
        return self.base_url + "/api/chat"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except TimeoutError as exc:
            raise LLMTimeoutError("LLM provider request timed out.") from exc
        except urllib.error.URLError as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError):
                raise LLMTimeoutError("LLM provider request timed out.") from exc
            raise LLMProviderUnavailableError("LLM provider is unavailable.") from exc
        except Exception as exc:
            raise LLMProviderUnavailableError("LLM provider request failed.") from exc
        try:
            text = raw["message"]["content"]
        except Exception as exc:
            raise LLMResponseFormatError("LLM provider returned an invalid response format.") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMResponseFormatError("LLM provider returned an empty response.")
        return LLMResponse(text=text.strip(), provider=self.name, model=self.model, raw=raw if isinstance(raw, dict) else None)


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    from app.config import get_settings

    resolved = settings or get_settings()
    provider = (resolved.llm_provider or "none").strip().lower()
    if provider == "none":
        return DisabledLLMProvider()
    if provider == "openai_compatible":
        return OpenAICompatibleProvider(resolved)
    if provider == "ollama":
        return OllamaProvider(resolved)
    raise LLMConfigurationError(f"Unsupported LLM provider: {provider!r}")


__all__ = [
    "DisabledLLMProvider",
    "LLMConfigurationError",
    "LLMError",
    "LLMProvider",
    "LLMProviderUnavailableError",
    "LLMResponse",
    "LLMResponseFormatError",
    "LLMTimeoutError",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "get_llm_provider",
]
