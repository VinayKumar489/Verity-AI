"""
verity/llm/groq_client.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Groq LLM provider client using Groq's OpenAI-compatible API.

Features
--------
- Temperature=0 by default (deterministic, reproducible outputs).
- Structured output via strict JSON Schema or json_object response format.
- Automatic retry with bounded exponential back-off on transient rate limits (RPM/TPM).
- Immediate non-retryable error handling for quota exhaustion (TPD/RPD) and authentication.
- On-disk prompt cache: responses stored as JSON files keyed by SHA-256 prompt hash.
- Strict credential redaction: GROQ_API_KEY is never logged, exposed, or committed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx

from verity.config import get_settings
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

logger = logging.getLogger(__name__)

# ── Retry configuration ───────────────────────────────────────────────────────
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_BACKOFF_BASE = 2.0


def to_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively transform a standard JSON Schema into a strict JSON Schema
    compatible with OpenAI/Groq structured output constraints:
    - Sets additionalProperties: false on every object.
    - Ensures all properties are in the 'required' list.
    """
    copied = copy.deepcopy(schema)

    def _convert(node: Any) -> Any:
        if not isinstance(node, dict):
            return node

        node_type = node.get("type")
        if node_type == "object" or "properties" in node:
            node["additionalProperties"] = False
            props = node.get("properties", {})
            # In strict mode, every defined property must be in required
            node["required"] = list(props.keys())
            for prop_name, prop_def in props.items():
                node["properties"][prop_name] = _convert(prop_def)
        elif node_type == "array" and "items" in node:
            node["items"] = _convert(node["items"])

        return node

    return _convert(copied)


class GroqClient(BaseLLMClient):
    """
    Thread-safe Groq LLM API client supporting structured outputs and caching.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
        cache_dir: str | Path | None = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        backoff_base: float = _DEFAULT_BACKOFF_BASE,
    ) -> None:
        settings = get_settings()

        resolved_key = api_key if api_key is not None else settings.groq_api_key
        if not resolved_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set. Add it to your .env file (see .env.example)."
            )

        self._api_key = resolved_key
        self._model = model or getattr(settings.llm.groq, "model", "openai/gpt-oss-20b")
        self._base_url = (base_url or getattr(settings.llm.groq, "base_url", "https://api.groq.com/openai/v1")).rstrip("/")
        self._temperature = temperature if temperature is not None else getattr(settings.llm.groq, "temperature", 0.0)
        self._max_output_tokens = (
            max_output_tokens if max_output_tokens is not None else getattr(settings.llm.groq, "max_output_tokens", 8192)
        )
        self._timeout = timeout if timeout is not None else getattr(settings.llm.groq, "timeout", 30.0)
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._last_usage: dict[str, Any] = {}
        self._session_prompt_tokens: int = 0
        self._session_completion_tokens: int = 0
        self._has_session_telemetry: bool = False

        # Resolve cache directory relative to project root
        _root = Path(__file__).resolve().parent.parent.parent
        resolved_cache = cache_dir or getattr(settings.llm.groq, "cache_dir", "cache/groq")
        self._cache_dir = Path(resolved_cache) if Path(resolved_cache).is_absolute() else _root / resolved_cache
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def provider(self) -> str:
        return "groq"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def last_usage(self) -> dict[str, Any]:
        """Return token usage statistics reported by the last Groq API response."""
        return self._last_usage

    def reset_token_usage(self) -> None:
        """Reset session or case-level accumulated token telemetry counters."""
        self._session_prompt_tokens = 0
        self._session_completion_tokens = 0
        self._has_session_telemetry = False

    def get_token_usage(self) -> dict[str, int | None]:
        """
        Return token usage statistics accumulated since last reset.
        If no telemetry was captured from the API or cache, return None for all fields.
        """
        if not self._has_session_telemetry:
            return {
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "prompt_tokens": None,
                "completion_tokens": None,
            }
        return {
            "input_tokens": self._session_prompt_tokens,
            "output_tokens": self._session_completion_tokens,
            "total_tokens": self._session_prompt_tokens + self._session_completion_tokens,
            "prompt_tokens": self._session_prompt_tokens,
            "completion_tokens": self._session_completion_tokens,
        }

    def __repr__(self) -> str:
        # Credential redaction in string representations
        return f"GroqClient(model='{self._model}', base_url='{self._base_url}', api_key='[REDACTED]')"

    # ── Public API ────────────────────────────────────────────────────────────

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
        Send a prompt to Groq and return the parsed JSON dict or raw string response.
        """
        extra_params = extra_params or {}
        cache_key = self._make_cache_key(
            prompt=prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            system_instruction=system_instruction,
            extra_params=extra_params,
        )
        cached = self._read_cache(cache_key)
        if cached is not None:
            logger.debug("Cache hit for Groq key=%s", cache_key[:12])
            return cached

        response_text = self._call_with_retry(
            prompt=prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            system_instruction=system_instruction,
            extra_params=extra_params,
        )

        result: dict[str, Any] | str
        if json_mode:
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError as exc:
                logger.warning("Groq model returned non-JSON despite json_mode=True: %s", response_text[:200])
                raise LLMResponseParsingError(
                    f"Groq response could not be parsed as JSON: {response_text[:300]!r}"
                ) from exc
        else:
            result = response_text

        self._write_cache(cache_key, result, usage=self._last_usage)
        return result

    # ── Internal Call with Retry ──────────────────────────────────────────────

    def _call_with_retry(
        self,
        prompt: str,
        json_mode: bool,
        response_schema: dict[str, Any] | None,
        system_instruction: str | None,
        extra_params: dict[str, Any],
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_output_tokens,
            **extra_params,
        }

        # Configure response_format for structured output
        if json_mode:
            if response_schema:
                try:
                    strict_schema = to_strict_json_schema(response_schema)
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "structured_response",
                            "strict": True,
                            "schema": strict_schema,
                        },
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not convert schema to strict json_schema (%s); falling back to json_object.", exc)
                    payload["response_format"] = {"type": "json_object"}
            else:
                payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "VerityAI/0.1.0",
        }

        endpoint = f"{self._base_url}/chat/completions"
        last_exc: Exception | None = None

        with httpx.Client(timeout=self._timeout) as client:
            for attempt in range(self._max_retries + 1):
                try:
                    resp = client.post(endpoint, json=payload, headers=headers)
                    status_code = resp.status_code

                    if status_code == 200:
                        data = resp.json()
                        choices = data.get("choices", [])
                        if not choices:
                            raise LLMResponseParsingError("Groq response contained empty choices array.")
                        usage = data.get("usage", {})
                        self._last_usage = usage
                        p_tokens = usage.get("prompt_tokens")
                        e_tokens = usage.get("completion_tokens")
                        if p_tokens is not None or e_tokens is not None:
                            self._has_session_telemetry = True
                            if p_tokens is not None:
                                self._session_prompt_tokens += int(p_tokens)
                            if e_tokens is not None:
                                self._session_completion_tokens += int(e_tokens)
                        return choices[0].get("message", {}).get("content", "")

                    # Error handling based on status code and message
                    err_body = resp.text
                    err_msg = err_body.lower()

                    if status_code in (401, 403):
                        logger.error("Groq authentication failure (%d): invalid or expired API key.", status_code)
                        raise LLMAuthenticationError(
                            f"Groq authentication error ({status_code}): please check GROQ_API_KEY."
                        )

                    if status_code == 404:
                        logger.error("Groq model '%s' not found (%d).", self._model, status_code)
                        raise LLMInvalidModelError(
                            f"Groq model '{self._model}' was not found: {err_body[:200]}"
                        )

                    # Quota vs transient rate limits
                    is_quota = (
                        status_code in (402, 429)
                        and any(
                            phrase in err_msg
                            for phrase in (
                                "insufficient_quota",
                                "quota exceeded",
                                "requests per day",
                                "tokens per day",
                                "per day",
                                "daily",
                                "tpd",
                                "rpd",
                            )
                        )
                    )

                    if is_quota:
                        logger.error("Groq hard quota exhausted: %s. Aborting retries immediately.", err_body[:200])
                        raise LLMQuotaExhaustedError(
                            f"Groq quota exhausted: {err_body[:200]}"
                        )

                    # Transient retryable error (e.g. RPM/TPM 429 or 5xx)
                    is_retryable = status_code in _RETRYABLE_STATUS_CODES
                    last_exc = LLMError(f"Groq API error ({status_code}): {err_body[:200]}")

                    if attempt < self._max_retries and is_retryable:
                        # Parse retry-after header if provided
                        retry_after = None
                        raw_ra = resp.headers.get("retry-after")
                        if raw_ra:
                            try:
                                retry_after = float(raw_ra)
                            except (ValueError, TypeError):
                                pass

                        if retry_after is not None and retry_after > 0:
                            delay = min(retry_after, 60.0)
                        else:
                            delay = min(self._backoff_base ** attempt, 30.0)

                        logger.warning(
                            "Groq API transient error (attempt %d/%d, status=%d): retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            status_code,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        if status_code == 429:
                            raise LLMRateLimitError(
                                f"Groq rate limit exceeded after {self._max_retries} retries: {err_body[:200]}"
                            ) from last_exc
                        raise last_exc

                except httpx.TimeoutException as exc:
                    last_exc = exc
                    if attempt < self._max_retries:
                        delay = min(self._backoff_base ** attempt, 30.0)
                        logger.warning(
                            "Groq API timeout (attempt %d/%d): retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        raise LLMTimeoutError(
                            f"Groq API call timed out after {self._max_retries} retries ({self._timeout}s timeout)."
                        ) from exc

                except (LLMError, EnvironmentError):
                    # Direct raise for non-retryable domain errors
                    raise

                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt < self._max_retries:
                        delay = min(self._backoff_base ** attempt, 30.0)
                        logger.warning(
                            "Groq unexpected error (attempt %d/%d): %s — retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            exc,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        break

        raise LLMError(f"Groq API call failed after {self._max_retries} retries.") from last_exc

    # ── Cache Helpers ─────────────────────────────────────────────────────────

    def _make_cache_key(self, **kwargs: Any) -> str:
        """Return a hex SHA-256 string keying this exact call."""
        payload = json.dumps(
            {"provider": self.provider, "model": self._model, "temperature": self._temperature, **kwargs},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> dict[str, Any] | str | None:
        cache_file = self._cache_dir / f"{key}.json"
        if not cache_file.exists():
            return None
        try:
            with cache_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
                usage = data.get("usage")
                if isinstance(usage, dict):
                    p_tokens = usage.get("prompt_tokens")
                    e_tokens = usage.get("completion_tokens")
                    if p_tokens is not None or e_tokens is not None:
                        self._has_session_telemetry = True
                        if p_tokens is not None:
                            self._session_prompt_tokens += int(p_tokens)
                        if e_tokens is not None:
                            self._session_completion_tokens += int(e_tokens)
                    self._last_usage = usage
                return data.get("result")
        except Exception:  # noqa: BLE001
            return None

    def _write_cache(
        self,
        key: str,
        result: dict[str, Any] | str,
        usage: dict[str, Any] | None = None,
    ) -> None:
        cache_file = self._cache_dir / f"{key}.json"
        try:
            payload: dict[str, Any] = {"key": key, "result": result}
            if usage is not None:
                payload["usage"] = usage
            with cache_file.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not write Groq cache file '%s': %s", cache_file, exc)
