"""
verity/llm
~~~~~~~~~~
LLM provider clients, factory, and unified error hierarchy.
"""
from verity.llm.base import (
    BaseLLMClient,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMError,
    LLMInvalidModelError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMResponseParsingError,
    LLMTimeoutError,
)
from verity.llm.factory import get_llm_client
from verity.llm.gemini_client import (
    GeminiClient,
    GeminiClientError,
    GeminiQuotaExhaustedError,
    GeminiRateLimitError,
)
from verity.llm.groq_client import (
    GroqClient,
    to_strict_json_schema,
)
from verity.llm.ollama_client import OllamaClient

__all__ = [
    "BaseLLMClient",
    "GeminiClient",
    "GeminiClientError",
    "GeminiQuotaExhaustedError",
    "GeminiRateLimitError",
    "GroqClient",
    "LLMAuthenticationError",
    "LLMConnectionError",
    "LLMError",
    "LLMInvalidModelError",
    "LLMQuotaExhaustedError",
    "LLMRateLimitError",
    "LLMResponseParsingError",
    "LLMTimeoutError",
    "OllamaClient",
    "get_llm_client",
    "to_strict_json_schema",
]
