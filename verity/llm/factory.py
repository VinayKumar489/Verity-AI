"""
verity/llm/factory.py
~~~~~~~~~~~~~~~~~~~~~
Factory for instantiating configured LLM clients (Groq, Gemini).
"""
from __future__ import annotations

import logging
from typing import Any

from verity.config import get_settings
from verity.llm.base import BaseLLMClient

logger = logging.getLogger(__name__)

_DEFAULT_CLIENT: BaseLLMClient | None = None


def get_llm_client(
    provider: str | None = None,
    *,
    force_new: bool = False,
    **kwargs: Any,
) -> BaseLLMClient:
    """
    Return an LLM client matching the requested provider or runtime configuration.

    Parameters
    ----------
    provider  : Optional explicit provider name ('groq', 'gemini', or 'ollama').
                Defaults to ``settings.llm.provider``.
    force_new : If True, instantiates a fresh client rather than reusing cached instance.
    kwargs    : Optional constructor overrides passed to the client.

    Returns
    -------
    BaseLLMClient : Configured GroqClient, GeminiClient, or OllamaClient instance.

    Raises
    ------
    ValueError : If an unsupported provider is requested.
    """
    global _DEFAULT_CLIENT

    settings = get_settings()
    active_provider = (provider or settings.llm.provider).lower().strip()

    if not force_new and _DEFAULT_CLIENT is not None and _DEFAULT_CLIENT.provider == active_provider and not kwargs:
        return _DEFAULT_CLIENT

    client: BaseLLMClient
    if active_provider == "groq":
        from verity.llm.groq_client import GroqClient
        client = GroqClient(**kwargs)
    elif active_provider == "gemini":
        from verity.llm.gemini_client import GeminiClient
        client = GeminiClient(**kwargs)
    elif active_provider == "ollama":
        from verity.llm.ollama_client import OllamaClient
        client = OllamaClient(**kwargs)
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{active_provider}'. Supported providers: 'groq', 'gemini', 'ollama'."
        )

    if not kwargs:
        _DEFAULT_CLIENT = client

    return client

