"""
verity/llm
~~~~~~~~~~
LLM provider clients, factory, and unified error hierarchy.
"""
from verity.llm.base import (
    BaseLLMClient,
    LLMAuthenticationError,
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

__all__ = [
    "BaseLLMClient",
    "GeminiClient",
    "GeminiClientError",
    "GeminiQuotaExhaustedError",
    "GeminiRateLimitError",
    "GroqClient",
    "LLMAuthenticationError",
    "LLMError",
    "LLMInvalidModelError",
    "LLMQuotaExhaustedError",
    "LLMRateLimitError",
    "LLMResponseParsingError",
    "LLMTimeoutError",
    "get_llm_client",
    "to_strict_json_schema",
]
