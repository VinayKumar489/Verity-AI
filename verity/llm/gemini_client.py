"""
verity/llm/gemini_client.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Thin wrapper around the Google Gen AI Python SDK (google-genai).

Features
--------
- Temperature=0 by default (deterministic, reproducible outputs).
- Automatic retry with exponential back-off on transient API errors.
- JSON-mode output via response_mime_type='application/json'.
- On-disk prompt cache: responses are stored as JSON files keyed by
  SHA-256(prompt + model + serialised params).  Repeated calls with
  identical inputs return cached results without touching the API.
- API key read from GEMINI_API_KEY env var (via .env); never hardcoded.

Usage
-----
    from verity.llm.gemini_client import GeminiClient

    client = GeminiClient()
    result = client.generate(prompt="List the eligibility criteria for PM-KISAN.")
    # result is a plain Python dict (JSON parsed) or a str if no schema given.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types as genai_types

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

# ── Exceptions ────────────────────────────────────────────────────────────────
class GeminiClientError(LLMError):
    """Base exception for Gemini client failures."""


class GeminiQuotaExhaustedError(GeminiClientError, LLMQuotaExhaustedError):
    """Raised when daily or absolute API quota is exhausted (non-retryable)."""


class GeminiRateLimitError(GeminiClientError, LLMRateLimitError):
    """Raised when transient per-minute rate limit is encountered."""


# ── Retry configuration ───────────────────────────────────────────────────────
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_DEFAULT_MAX_RETRIES = 5
_DEFAULT_BACKOFF_BASE = 2.0  # seconds; delay = base ** attempt


class GeminiClient(BaseLLMClient):
    """
    Thread-safe Gemini API wrapper with caching and retry logic.

    Parameters
    ----------
    cache_dir     : Directory for on-disk prompt cache.  Defaults to
                    ``settings.llm.cache_dir`` resolved from project root.
    max_retries   : Maximum retry attempts on transient errors.
    backoff_base  : Base for exponential back-off (seconds).
    """

    def __init__(
        self,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
        cache_dir: str | Path | None = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        backoff_base: float = _DEFAULT_BACKOFF_BASE,
    ) -> None:
        settings = get_settings()

        api_key = settings.gemini_api_key
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set.  "
                "Add it to your .env file (see .env.example)."
            )

        if timeout is not None and timeout > 0:
            self._client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(timeout=int(timeout * 1000)),
            )
        else:
            self._client = genai.Client(api_key=api_key)
        self._model: str = model or "gemini-2.0-flash"
        self._temperature: float = settings.llm.temperature if temperature is None else temperature
        self._max_output_tokens: int = settings.llm.max_output_tokens if max_output_tokens is None else max_output_tokens
        self._timeout: float | None = timeout
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self.last_usage: dict[str, Any] = {}

        # Resolve cache directory relative to project root
        _root = Path(__file__).resolve().parent.parent.parent
        self._cache_dir = Path(cache_dir) if cache_dir else _root / settings.llm.cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def provider(self) -> str:
        """Provider name."""
        return "gemini"

    @property
    def model_name(self) -> str:
        """Active model identifier."""
        return self._model

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        *,
        json_mode: bool = True,
        response_schema: dict | None = None,
        system_instruction: str | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict | str:
        """
        Send a prompt to Gemini and return the parsed response.

        Parameters
        ----------
        prompt             : User-turn text.
        json_mode          : If True, request JSON output (application/json).
        response_schema    : Optional JSON Schema dict to constrain the response.
        system_instruction : Optional system prompt prepended to the conversation.
        extra_params       : Additional kwargs forwarded to GenerateContentConfig.

        Returns
        -------
        Parsed JSON (dict) when json_mode=True, otherwise the raw text string.
        """
        extra_params = dict(extra_params or {})
        if "num_predict" in extra_params:
            num_pred = extra_params.pop("num_predict")
            extra_params.setdefault("max_output_tokens", num_pred)

        cache_key = self._make_cache_key(
            prompt=prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            system_instruction=system_instruction,
            extra_params=extra_params,
        )
        cached = self._read_cache(cache_key)
        if cached is not None:
            logger.debug("Cache hit for key=%s", cache_key[:12])
            self.last_usage = {"cache_hit": True, "provider": "gemini", "model": self._model}
            return cached

        response_text = self._call_with_retry(
            prompt=prompt,
            json_mode=json_mode,
            response_schema=response_schema,
            system_instruction=system_instruction,
            extra_params=extra_params,
        )

        result: dict | str
        if json_mode:
            try:
                result = json.loads(response_text)
            except json.JSONDecodeError:
                logger.warning("Model returned non-JSON despite json_mode=True; returning raw text.")
                result = response_text
        else:
            result = response_text

        self._write_cache(cache_key, result)
        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _call_with_retry(
        self,
        prompt: str,
        json_mode: bool,
        response_schema: dict | None,
        system_instruction: str | None,
        extra_params: dict[str, Any],
    ) -> str:
        config_kwargs: dict[str, Any] = {
            "temperature": self._temperature,
            "max_output_tokens": self._max_output_tokens,
            **extra_params,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"
        if response_schema:
            config_kwargs["response_json_schema"] = response_schema
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        config = genai_types.GenerateContentConfig(**config_kwargs)

        last_exc: Exception | None = None
        last_status: int | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=config,
                )
                um = getattr(response, "usage_metadata", None)
                self.last_usage = {
                    "cache_hit": False,
                    "provider": "gemini",
                    "model": self._model,
                    "input_tokens": getattr(um, "prompt_token_count", None) if um else None,
                    "output_tokens": getattr(um, "candidates_token_count", None) if um else None,
                }
                return response.text or ""
            except Exception as exc:  # noqa: BLE001
                status_code = getattr(exc, "status_code", None) or getattr(
                    getattr(exc, "response", None), "status_code", None
                )
                if status_code is None:
                    code_attr = getattr(exc, "code", None)
                    if isinstance(code_attr, int):
                        status_code = code_attr
                last_status = status_code
                err_msg = str(exc).lower()

                # Never retry auth or permission errors (401 / 403)
                if (
                    status_code in (401, 403)
                    or "401" in err_msg
                    or "403" in err_msg
                    or "unauthorized" in err_msg
                    or "unauthenticated" in err_msg
                    or "api_key_invalid" in err_msg
                    or "permission_denied" in err_msg
                ):
                    raise LLMAuthenticationError(f"Gemini authentication/permission error ({status_code}): {exc}") from exc

                # Timeout errors
                if isinstance(exc, TimeoutError) or "timed out" in err_msg or "timeout" in err_msg:
                    raise LLMTimeoutError(f"Gemini request timed out: {exc}") from exc

                # Distinguish daily quota exhaustion from temporary rate limits
                is_daily_quota = (
                    status_code == 429
                    and any(
                        kw in err_msg
                        for kw in (
                            "quota exceeded for quota metric",
                            "requests per day",
                            "per day",
                            "daily",
                            "free tier",
                            "freetier",
                        )
                    )
                ) or ("resource_exhausted" in err_msg and ("per day" in err_msg or "daily" in err_msg or "day" in err_msg))

                if is_daily_quota:
                    logger.error("Gemini daily quota exhausted: %s. Halting retries immediately.", exc)
                    raise GeminiQuotaExhaustedError(f"Gemini daily quota exhausted: {exc}") from exc

                is_retryable = status_code in _RETRYABLE_STATUS_CODES if status_code else True
                last_exc = exc
                if attempt < self._max_retries and is_retryable:
                    # Respect Retry-After if provided
                    retry_after: float | None = None
                    resp_obj = getattr(exc, "response", None)
                    if resp_obj and hasattr(resp_obj, "headers"):
                        raw_ra = resp_obj.headers.get("retry-after")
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
                        "Gemini API transient error (attempt %d/%d, status=%s): %s — retrying in %.1fs",
                        attempt + 1,
                        self._max_retries,
                        status_code,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                else:
                    break

        if last_status == 429:
            raise GeminiRateLimitError(
                f"Gemini rate limit exceeded after {self._max_retries} retries."
            ) from last_exc

        raise GeminiClientError(
            f"Gemini API call failed (status={last_status}) after {self._max_retries} retries: {last_exc}"
        ) from last_exc

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _make_cache_key(self, **kwargs: Any) -> str:
        """Return a hex SHA-256 string keying this exact call."""
        payload = json.dumps(
            {"provider": self.provider, "model": self._model, "temperature": self._temperature, **kwargs},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> dict | str | None:
        p = self._cache_path(key)
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _write_cache(self, key: str, value: dict | str) -> None:
        try:
            self._cache_path(key).write_text(
                json.dumps(value, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not write cache entry %s: %s", key[:12], exc)
