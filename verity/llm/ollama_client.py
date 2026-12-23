"""
verity/llm/ollama_client.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Ollama local LLM provider client using Ollama's native REST API.

Features
--------
- Temperature=0 by default (deterministic, reproducible outputs).
- Structured output via Ollama's native 'format' parameter (JSON Schema or "json").
- Automatic retry with bounded exponential back-off on transient network/server errors.
- Immediate non-retryable handling for missing models (HTTP 404).
- Connection error handling with clear daemon reachability diagnostics.
- On-disk prompt cache: responses stored as JSON files keyed by SHA-256 prompt hash.
- Safe logging without exposing secrets or sensitive payload content unnecessarily.
"""
from __future__ import annotations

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
    LLMConnectionError,
    LLMError,
    LLMInvalidModelError,
    LLMResponseParsingError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

# ── Defaults & Retry Configuration ────────────────────────────────────────────
_DEFAULT_BASE_URL = "http://localhost:11434"
_DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
_DEFAULT_TIMEOUT = 240.0
_DEFAULT_MAX_RETRIES = 0
_DEFAULT_BACKOFF_BASE = 1.5
_RETRYABLE_STATUS_CODES = {500, 502, 503, 504}


class OllamaClient(BaseLLMClient):
    """
    Thread-safe Ollama local LLM client supporting structured outputs,
    connection diagnostics, and prompt caching.
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        timeout: float | None = None,
        cache_dir: str | Path | None = None,
        max_retries: int | None = None,
        backoff_base: float = _DEFAULT_BACKOFF_BASE,
    ) -> None:
        settings = get_settings()
        ollama_cfg = getattr(settings.llm, "ollama", None)

        self._model = (
            model
            or getattr(ollama_cfg, "model", None)
            or _DEFAULT_MODEL
        )
        raw_url = (
            base_url
            or getattr(ollama_cfg, "base_url", None)
            or _DEFAULT_BASE_URL
        )
        self._base_url = raw_url.rstrip("/")
        self._temperature = (
            temperature
            if temperature is not None
            else getattr(ollama_cfg, "temperature", 0.0)
        )
        self._max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else getattr(ollama_cfg, "max_output_tokens", 4096)
        )
        self._timeout = (
            timeout
            if timeout is not None
            else getattr(ollama_cfg, "timeout", _DEFAULT_TIMEOUT)
        )
        self._max_retries = (
            max_retries
            if max_retries is not None
            else getattr(ollama_cfg, "max_retries", _DEFAULT_MAX_RETRIES)
        )
        self._backoff_base = backoff_base
        self._last_usage: dict[str, Any] = {}
        self._session_prompt_tokens: int = 0
        self._session_completion_tokens: int = 0
        self._has_session_telemetry: bool = False

        # Resolve cache directory relative to project root
        _root = Path(__file__).resolve().parent.parent.parent
        resolved_cache = (
            cache_dir
            or getattr(ollama_cfg, "cache_dir", None)
            or "cache/ollama"
        )
        self._cache_dir = (
            Path(resolved_cache)
            if Path(resolved_cache).is_absolute()
            else _root / resolved_cache
        )
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def provider(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def last_usage(self) -> dict[str, Any]:
        """Return resource/token statistics from the last Ollama generation response."""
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
        return f"OllamaClient(model='{self._model}', base_url='{self._base_url}')"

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
        Send a prompt to Ollama and return the parsed JSON dict or raw string response.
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
            logger.debug("Cache hit for Ollama key=%s", cache_key[:12])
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
                logger.warning(
                    "Ollama model returned non-JSON despite json_mode=True: %s",
                    response_text[:200],
                )
                raise LLMResponseParsingError(
                    f"Ollama response could not be parsed as JSON: {response_text[:300]!r}"
                ) from exc

            if not isinstance(result, (dict, list)):
                raise LLMResponseParsingError(
                    f"Ollama JSON response must be a dict or list, got {type(result).__name__}."
                )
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

        options: dict[str, Any] = {
            "temperature": self._temperature,
            "num_predict": self._max_output_tokens,
        }
        if extra_params:
            options.update(extra_params)

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": options,
        }

        # Ollama supports native JSON Schema or format="json" in /api/chat
        if json_mode:
            if response_schema:
                payload["format"] = response_schema
            else:
                payload["format"] = "json"

        headers = {
            "Content-Type": "application/json",
            "User-Agent": "VerityAI/0.1.0",
        }

        endpoint = f"{self._base_url}/api/chat"
        last_exc: Exception | None = None

        with httpx.Client(timeout=self._timeout) as client:
            for attempt in range(self._max_retries + 1):
                try:
                    resp = client.post(endpoint, json=payload, headers=headers)
                    status_code = resp.status_code

                    if status_code == 200:
                        data = resp.json()
                        msg_obj = data.get("message", {})
                        content = msg_obj.get("content")
                        if content is None:
                            raise LLMResponseParsingError("Ollama response missing message content.")

                        p_tokens = data.get("prompt_eval_count")
                        e_tokens = data.get("eval_count")
                        if p_tokens is not None or e_tokens is not None:
                            self._has_session_telemetry = True
                            if p_tokens is not None:
                                self._session_prompt_tokens += int(p_tokens)
                            if e_tokens is not None:
                                self._session_completion_tokens += int(e_tokens)

                        self._last_usage = {
                            "prompt_eval_count": p_tokens or 0,
                            "prompt_eval_duration": data.get("prompt_eval_duration", 0),
                            "eval_count": e_tokens or 0,
                            "eval_duration": data.get("eval_duration", 0),
                            "total_duration": data.get("total_duration", 0),
                            "load_duration": data.get("load_duration", 0),
                        }
                        return content

                    err_body = resp.text

                    if status_code == 404:
                        logger.error("Ollama model '%s' not found (%d).", self._model, status_code)
                        raise LLMInvalidModelError(
                            f"Ollama model '{self._model}' was not found: {err_body[:200]}"
                        )

                    is_retryable = status_code in _RETRYABLE_STATUS_CODES
                    last_exc = LLMError(f"Ollama server error ({status_code}): {err_body[:200]}") if is_retryable else LLMError(f"Ollama API error ({status_code}): {err_body[:200]}")

                    if attempt < self._max_retries and is_retryable:
                        delay = min(self._backoff_base ** attempt, 30.0)
                        logger.warning(
                            "Ollama API transient error (attempt %d/%d, status=%d): retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            status_code,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        raise last_exc

                except (httpx.ConnectError, httpx.NetworkError) as exc:
                    last_exc = exc
                    if attempt < self._max_retries:
                        delay = min(self._backoff_base ** attempt, 30.0)
                        logger.warning(
                            "Ollama connection error (attempt %d/%d): %s — retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            exc,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        raise LLMConnectionError(
                            f"Failed to connect to Ollama server at '{self._base_url}'. "
                            f"Please ensure Ollama is installed and running (`ollama serve`). "
                            f"Original error: {exc}"
                        ) from exc

                except httpx.TimeoutException as exc:
                    last_exc = exc
                    if attempt < self._max_retries:
                        delay = min(self._backoff_base ** attempt, 30.0)
                        logger.warning(
                            "Ollama request timeout (attempt %d/%d): retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        retries_str = f"after {self._max_retries} retries " if self._max_retries > 0 else ""
                        raise LLMTimeoutError(
                            f"Ollama API call timed out {retries_str}({self._timeout}s timeout)."
                        ) from exc

                except (LLMError, EnvironmentError):
                    raise

                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt < self._max_retries:
                        delay = min(self._backoff_base ** attempt, 30.0)
                        logger.warning(
                            "Ollama unexpected error (attempt %d/%d): %s — retrying in %.1fs",
                            attempt + 1,
                            self._max_retries,
                            exc,
                            delay,
                        )
                        time.sleep(delay)
                    else:
                        break

        raise LLMError(f"Ollama API call failed after {self._max_retries} retries.") from last_exc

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
                    p_tokens = usage.get("prompt_eval_count")
                    e_tokens = usage.get("eval_count")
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
            logger.warning("Could not write Ollama cache file '%s': %s", cache_file, exc)
