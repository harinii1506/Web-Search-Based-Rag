"""Extensible LLM service powered by the official Groq Python SDK."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Generator, Optional

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    RateLimitError,
)

from config.settings import settings

logger = logging.getLogger(__name__)

NON_CHAT_MODEL_KEYWORDS = (
    "whisper",
    "orpheus",
    "prompt-guard",
    "safeguard",
    "tts",
    "stt",
    "guard",
)


class LLMUnavailableError(RuntimeError):
    """Raised when the configured LLM backend fails, is unconfigured, or is unreachable."""


class ModelUnavailableError(LLMUnavailableError):
    """Raised specifically when a requested Groq model does not exist or is inaccessible."""


class BaseLLMProvider(ABC):
    """Abstract interface for LLM providers."""

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Check whether the provider is configured and ready."""

    @abstractmethod
    def list_models(self, force_refresh: bool = False) -> list[str]:
        """Return available chat/text-generation model names."""

    @abstractmethod
    def verify_model(self, model_name: Optional[str] = None) -> tuple[bool, str]:
        """Verify model accessibility with a minimal completion request."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Execute a non-streaming chat completion request."""

    @abstractmethod
    def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """Yield response text chunks for a streaming chat completion request."""


class GroqProvider(BaseLLMProvider):
    """Cloud LLM inference provider using the official Groq Chat Completions API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else settings.groq_api_key).strip()
        self.model = (model or settings.groq_model).strip()
        self.fallback_model = (fallback_model or settings.groq_fallback_model).strip()
        self.active_model = self.model
        self.temperature = settings.groq_temperature if temperature is None else temperature
        self.max_tokens = settings.groq_max_tokens if max_tokens is None else max_tokens
        self.timeout = settings.groq_timeout if timeout is None else timeout
        self.max_retries = settings.groq_max_retries if max_retries is None else max_retries
        self._client: Optional[Groq] = None
        self._cached_models: Optional[list[str]] = None

    def _get_client(self) -> Groq:
        if not self.api_key:
            raise LLMUnavailableError(
                "Groq API key is missing. Add GROQ_API_KEY to your .env file to generate responses."
            )
        if not self.model:
            raise LLMUnavailableError("Groq model is not configured. Set GROQ_MODEL in your .env file.")
        if self._client is None:
            # Disable SDK-level retries so application-level bounded backoff is the sole retry layer
            self._client = Groq(
                api_key=self.api_key,
                timeout=float(self.timeout),
                max_retries=0,
            )
        return self._client

    @staticmethod
    def is_chat_model(model_id: str) -> bool:
        """Filter out audio, TTS, and safety-guard models."""
        lower = (model_id or "").lower()
        if not lower:
            return False
        return not any(kw in lower for kw in NON_CHAT_MODEL_KEYWORDS)

    @staticmethod
    def _sanitize_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Normalize messages to valid Groq Chat Completions roles."""
        cleaned: list[dict[str, str]] = []
        for msg in messages or []:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role in ("system", "user", "assistant") and isinstance(content, str) and content.strip():
                cleaned.append({"role": role, "content": content})
        if not cleaned:
            raise LLMUnavailableError("Cannot send an empty message list to Groq.")
        return cleaned

    @staticmethod
    def _extract_retry_after(exc: Exception) -> Optional[float]:
        """Parse Retry-After header in seconds if present on an API error."""
        response = getattr(exc, "response", None)
        if response is None:
            return None
        headers = getattr(response, "headers", None) or {}
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if not raw:
            return None
        try:
            return max(0.5, min(30.0, float(raw)))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _is_model_access_error(exc: Exception) -> bool:
        """Return True if the error indicates an unavailable or non-existent model."""
        status = getattr(exc, "status_code", 0)
        msg = str(exc).lower()
        if status == 404:
            return True
        if isinstance(exc, BadRequestError) and "model" in msg and any(
            hint in msg for hint in ("not found", "does not exist", "decommissioned", "unavailable", "not supported")
        ):
            return True
        return False

    @classmethod
    def _map_permanent_error(cls, exc: Exception, model_name: str) -> LLMUnavailableError:
        """Map non-retryable Groq exceptions to user-friendly messages without leaking secrets."""
        if isinstance(exc, AuthenticationError):
            return LLMUnavailableError(
                "Groq authentication failed. Please verify that your GROQ_API_KEY in .env is valid."
            )
        if cls._is_model_access_error(exc):
            return ModelUnavailableError(
                f"Groq model '{model_name}' is unavailable or not enabled for this API key."
            )
        if isinstance(exc, BadRequestError):
            msg = str(exc).lower()
            if "context" in msg or "token" in msg or "too large" in msg or "length" in msg:
                return LLMUnavailableError(
                    "The prompt and retrieved context exceeded the model's token limit. "
                    "Try lowering Top-K or asking a more focused question."
                )
            return LLMUnavailableError("Invalid request rejected by Groq API. Check model parameters and try again.")
        if isinstance(exc, APIStatusError):
            status = getattr(exc, "status_code", 0)
            return LLMUnavailableError(f"Groq API error (HTTP {status}). Please try again later.")
        return LLMUnavailableError(f"Groq request failed: {type(exc).__name__}")

    def _call_with_retry(self, fn, model_name: str):
        """Execute a Groq API call with bounded exponential backoff for transient errors only."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except (AuthenticationError, BadRequestError) as exc:
                raise self._map_permanent_error(exc, model_name) from exc
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self._extract_retry_after(exc)
                if delay is None:
                    delay = min(16.0, 1.0 * (2**attempt))
                logger.warning("Transient Groq error (%s), retrying in %.1fs...", type(exc).__name__, delay)
                time.sleep(delay)
            except APIStatusError as exc:
                status = getattr(exc, "status_code", 0)
                if status >= 500 and attempt < self.max_retries:
                    last_exc = exc
                    delay = self._extract_retry_after(exc) or min(16.0, 1.0 * (2**attempt))
                    logger.warning("Groq server error (HTTP %s), retrying in %.1fs...", status, delay)
                    time.sleep(delay)
                    continue
                raise self._map_permanent_error(exc, model_name) from exc

        if isinstance(last_exc, RateLimitError):
            raise LLMUnavailableError(
                "Groq API rate limit exceeded. Please wait a moment and try again."
            ) from last_exc
        if isinstance(last_exc, APITimeoutError):
            raise LLMUnavailableError(
                f"Groq API request timed out after {self.timeout}s. Please try again."
            ) from last_exc
        if isinstance(last_exc, APIConnectionError):
            raise LLMUnavailableError(
                "Unable to connect to the Groq API. Check your internet connection and try again."
            ) from last_exc
        raise LLMUnavailableError("Groq API is temporarily unavailable. Please try again.") from last_exc

    def is_available(self) -> tuple[bool, str]:
        """Check if Groq API key and model are configured."""
        if not self.api_key:
            return False, "Groq API key is missing. Set GROQ_API_KEY in .env."
        if not self.model:
            return False, "Groq model is not configured."
        return True, "Groq API configured"

    def list_models(self, force_refresh: bool = False) -> list[str]:
        """Fetch active chat/text-generation models from Groq client.models.list()."""
        defaults = list(settings.groq_default_models)
        if not self.api_key:
            return defaults
        if self._cached_models is not None and not force_refresh:
            return self._cached_models
        try:
            client = self._get_client()
            resp = client.models.list()
            ids = [
                m.id
                for m in (getattr(resp, "data", None) or [])
                if getattr(m, "id", None) and self.is_chat_model(m.id)
            ]
            if ids:
                priority = {
                    self.model: 0,
                    self.fallback_model: 1,
                }
                sorted_ids = sorted(set(ids), key=lambda x: (priority.get(x, 2), x))
                self._cached_models = sorted_ids
                return sorted_ids
        except Exception as exc:
            logger.debug("Could not fetch Groq model list: %s", type(exc).__name__)
        return defaults

    def verify_model(self, model_name: Optional[str] = None) -> tuple[bool, str]:
        """Verify actual model accessibility using a minimal completion request."""
        target = (model_name or self.model).strip()
        if not target:
            return False, "No model specified."
        try:
            client = self._get_client()
            resp = client.chat.completions.create(
                model=target,
                messages=[{"role": "user", "content": "Reply OK"}],
                max_completion_tokens=64,
                temperature=0.0,
                stream=False,
            )
            choices = getattr(resp, "choices", None) or []
            if not choices:
                return False, f"Model '{target}' returned no choices."
            return True, f"Model '{target}' is accessible."
        except AuthenticationError:
            return False, "Groq authentication failed. Verify GROQ_API_KEY in .env."
        except (BadRequestError, APIStatusError) as exc:
            mapped = self._map_permanent_error(exc, target)
            return False, str(mapped)
        except (APIConnectionError, APITimeoutError) as exc:
            return False, f"Network/timeout error while verifying '{target}': {type(exc).__name__}"
        except Exception as exc:
            return False, f"Failed to verify '{target}': {type(exc).__name__}"

    def _candidate_models(self) -> list[str]:
        candidates = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            candidates.append(self.fallback_model)
        return candidates

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Execute a non-streaming Groq chat completion with automatic model fallback."""
        client = self._get_client()
        sanitized = self._sanitize_messages(messages)
        temp = self.temperature if temperature is None else temperature
        tokens = self.max_tokens if max_tokens is None else max_tokens

        last_model_err: Optional[ModelUnavailableError] = None
        for candidate in self._candidate_models():
            try:
                def _invoke() -> Any:
                    return client.chat.completions.create(
                        model=candidate,
                        messages=sanitized,
                        temperature=temp,
                        max_completion_tokens=tokens,
                        stream=False,
                    )

                response = self._call_with_retry(_invoke, candidate)
                choices = getattr(response, "choices", None) or []
                if not choices or not getattr(choices[0], "message", None):
                    raise LLMUnavailableError("Groq returned an empty or malformed response.")
                content = choices[0].message.content
                if not content or not content.strip():
                    raise LLMUnavailableError("Groq returned an empty response.")
                self.active_model = candidate
                return content
            except ModelUnavailableError as exc:
                logger.warning("Model '%s' unavailable, trying fallback if configured.", candidate)
                last_model_err = exc
                continue

        raise last_model_err or LLMUnavailableError("No accessible Groq model was available.")

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """Stream only final answer content tokens (ignoring internal reasoning fields)."""
        client = self._get_client()
        sanitized = self._sanitize_messages(messages)
        temp = self.temperature if temperature is None else temperature
        tokens = self.max_tokens if max_tokens is None else max_tokens

        stream = None
        chosen_model = self.model
        last_model_err: Optional[ModelUnavailableError] = None

        for candidate in self._candidate_models():
            try:
                def _open_stream() -> Any:
                    return client.chat.completions.create(
                        model=candidate,
                        messages=sanitized,
                        temperature=temp,
                        max_completion_tokens=tokens,
                        stream=True,
                    )

                stream = self._call_with_retry(_open_stream, candidate)
                chosen_model = candidate
                self.active_model = candidate
                break
            except ModelUnavailableError as exc:
                logger.warning("Model '%s' unavailable for streaming, trying fallback if configured.", candidate)
                last_model_err = exc
                continue

        if stream is None:
            raise last_model_err or LLMUnavailableError("No accessible Groq model was available.")

        yielded_any = False
        try:
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                # Strictly extract only delta.content; never expose internal reasoning fields
                content = getattr(delta, "content", None) if delta else None
                if content:
                    yielded_any = True
                    yield content
        except (RateLimitError, APITimeoutError, APIConnectionError, APIStatusError) as exc:
            # Never auto-restart an interrupted stream after partial text has been displayed
            logger.warning("Groq stream interrupted (yielded_any=%s): %s", yielded_any, type(exc).__name__)
            if yielded_any:
                yield "\n\n⚠️ *[Response stream interrupted due to a Groq API error.]*"
                return
            raise self._map_permanent_error(exc, chosen_model) from exc
        except Exception as exc:
            logger.warning("Unexpected stream error (yielded_any=%s): %s", yielded_any, type(exc).__name__)
            if yielded_any:
                yield "\n\n⚠️ *[Response stream interrupted unexpectedly.]*"
                return
            raise LLMUnavailableError(f"Streaming failed: {type(exc).__name__}") from exc

        if not yielded_any:
            raise LLMUnavailableError("Groq returned an empty streaming response.")


class LLMService:
    """High-level LLM facade configured from centralized application settings."""

    def __init__(
        self,
        provider: Optional[BaseLLMProvider] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> None:
        if provider is not None:
            self.provider = provider
        elif settings.llm_provider.lower() == "groq":
            self.provider = GroqProvider(
                api_key=api_key,
                model=model,
                fallback_model=fallback_model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")

    @property
    def active_model(self) -> str:
        return getattr(self.provider, "active_model", settings.groq_model)

    def is_available(self) -> tuple[bool, str]:
        return self.provider.is_available()

    def list_models(self, force_refresh: bool = False) -> list[str]:
        return self.provider.list_models(force_refresh=force_refresh)

    def verify_model(self, model_name: Optional[str] = None) -> tuple[bool, str]:
        return self.provider.verify_model(model_name=model_name)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        return self.provider.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        return self.provider.stream_chat(messages=messages, temperature=temperature, max_tokens=max_tokens)
