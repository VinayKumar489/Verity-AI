"""
verity/llm/base.py
~~~~~~~~~~~~~~~~~~
Abstract base class and unified exception hierarchy for LLM provider clients.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


# ── Common LLM Exception Hierarchy ───────────────────────────────────────────

class LLMError(Exception):
    """Base exception for all LLM client failures."""


class LLMAuthenticationError(LLMError):
    """Raised when API key or credentials are invalid or missing (non-retryable)."""


class LLMQuotaExhaustedError(LLMError):
    """Raised when daily, monthly, or hard token/request quota is exhausted (non-retryable)."""


class LLMRateLimitError(LLMError):
    """Raised when transient rate limits (RPM/TPM) are exhausted after backoff retries."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM provider request times out."""


class LLMConnectionError(LLMError):
    """Raised when communication with the LLM server fails due to network/daemon connection error."""


class LLMInvalidModelError(LLMError):
    """Raised when the specified model identifier is invalid or unavailable."""


class LLMResponseParsingError(LLMError):
    """Raised when model response cannot be parsed into expected format or schema."""


# ── Abstract Base LLM Client ─────────────────────────────────────────────────

class BaseLLMClient(ABC):
    """
    Abstract interface for LLM provider wrappers (Gemini, Groq, etc.).
    """

    @property
    @abstractmethod
    def provider(self) -> str:
        """Name of the provider (e.g., 'gemini', 'groq')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the active model checkpoint/identifier."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = True,
        response_schema: dict[str, Any] | None = None,
        system_instruction: str | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any] | str:
        """
        Send a prompt to the LLM and return the parsed response.

        Parameters
        ----------
        prompt             : User-turn text.
        json_mode          : If True, request JSON output.
        response_schema    : Optional JSON Schema dict to constrain the response.
        system_instruction : Optional system prompt prepended to the conversation.
        extra_params       : Additional provider-specific kwargs.

        Returns
        -------
        Parsed JSON (dict) when json_mode=True, otherwise raw text string.
        """

