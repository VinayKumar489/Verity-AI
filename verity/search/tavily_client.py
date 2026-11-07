"""
verity/search/tavily_client.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Tavily Search API client for official government document candidate discovery.

Handles authentication, timeouts, bounded retries for transient errors, rate limits,
and structural response validation while protecting credentials from logs.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

import httpx

from verity.search.schemas import TavilySearchResult

logger = logging.getLogger(__name__)

DEFAULT_TAVILY_BASE_URL: str = "https://api.tavily.com"
DEFAULT_TIMEOUT_SEC: float = 10.0
DEFAULT_MAX_RETRIES: int = 2
TRANSIENT_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


# ── Exception Hierarchy ───────────────────────────────────────────────────────

class TavilyError(Exception):
    """Base exception for all Tavily Search API client errors."""


class TavilyNotConfiguredError(TavilyError):
    """Raised when Tavily search is requested but TAVILY_API_KEY is not configured."""


class TavilyAuthError(TavilyError):
    """Raised on 401 Unauthorized / invalid API key responses."""


class TavilyRateLimitError(TavilyError):
    """Raised when Tavily API rate limit (429) is exceeded."""


class TavilyConnectionError(TavilyError):
    """Raised on network timeout or transport failure after bounded retries."""


class TavilyResponseError(TavilyError):
    """Raised when Tavily returns an unexpected HTTP error or malformed payload."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def mask_api_key(api_key: str) -> str:
    """Mask an API key for safe logging (e.g. 'tvly-***' or '***')."""
    if not api_key:
        return "[NOT_SET]"
    if len(api_key) <= 8:
        return "***"
    return f"{api_key[:5]}...{api_key[-3:]}"


# ── Tavily Client Implementation ──────────────────────────────────────────────

class TavilyClient:
    """
    HTTP client for the Tavily Search API.

    Parameters
    ----------
    api_key     : Tavily API key string. If None, reads from get_settings().tavily_api_key.
    base_url    : Base URL for Tavily API endpoints.
    timeout     : Request timeout in seconds.
    max_retries : Maximum bounded retries for transient errors (default 2).
    http_client : Optional pre-configured httpx.Client (enables mocking in tests).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_TAVILY_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        if api_key is None:
            try:
                from verity.config import get_settings
                api_key = get_settings().tavily_api_key
            except Exception:
                api_key = ""

        self._api_key = (api_key or "").strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_retries = max(0, max_retries)
        self._client = http_client

    @property
    def is_available(self) -> bool:
        """Return True if an API key is present and configured, False otherwise."""
        return bool(self._api_key)

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(timeout=self._timeout)

    def search(
        self,
        query: str,
        search_depth: str = "advanced",
        max_results: int = 5,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
    ) -> list[TavilySearchResult]:
        """
        Execute a search request against Tavily Search API.

        Parameters
        ----------
        query           : Search query text.
        search_depth    : "basic" or "advanced".
        max_results     : Maximum number of candidate results to return (1-20).
        include_domains : Restrict results to these domains (e.g. ['gov.in', 'nic.in']).
        exclude_domains : Exclude specific domains.

        Returns
        -------
        list[TavilySearchResult] : List of candidate results (snippets + URLs).

        Raises
        ------
        TavilyNotConfiguredError : If API key is missing.
        TavilyAuthError          : On 401 Unauthorized.
        TavilyRateLimitError     : On 429 Too Many Requests.
        TavilyConnectionError    : On persistent connection or timeout failures.
        TavilyResponseError      : On unexpected HTTP errors or malformed JSON.
        """
        if not self.is_available:
            raise TavilyNotConfiguredError(
                "Tavily Search API is not configured. Set TAVILY_API_KEY in the environment or .env file."
            )

        clean_query = query.strip()
        if not clean_query:
            return []

        payload: dict[str, Any] = {
            "api_key": self._api_key,
            "query": clean_query,
            "search_depth": search_depth,
            "max_results": max(1, min(max_results, 20)),
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }
        if include_domains:
            payload["include_domains"] = include_domains
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains

        endpoint = f"{self._base_url}/search"
        client = self._get_client()

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                t0 = time.perf_counter()
                logger.debug("Tavily search attempt %d/%d for query: %r", attempt + 1, self._max_retries + 1, clean_query[:60])
                
                resp = client.post(endpoint, json=payload, headers={"Content-Type": "application/json"})
                elapsed = time.perf_counter() - t0

                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except Exception as json_err:
                        raise TavilyResponseError(f"Malformed JSON response from Tavily API: {json_err}") from json_err

                    raw_results = data.get("results", [])
                    results: list[TavilySearchResult] = []
                    for item in raw_results:
                        url = (item.get("url") or "").strip()
                        title = (item.get("title") or "").strip()
                        content = (item.get("content") or "").strip()
                        score = float(item.get("score") or 0.0)
                        pub_date = item.get("published_date")
                        if url:
                            results.append(
                                TavilySearchResult(
                                    title=title,
                                    url=url,
                                    content=content,
                                    score=score,
                                    published_date=pub_date,
                                    raw_content=item.get("raw_content"),
                                )
                            )
                    logger.info("Tavily search succeeded in %.2fs: %d candidate result(s).", elapsed, len(results))
                    return results

                # Handle specific error status codes
                if resp.status_code == 401:
                    logger.error("Tavily API authentication failed (HTTP 401).")
                    raise TavilyAuthError("Tavily API authentication failed: invalid or unauthorized TAVILY_API_KEY.")

                if resp.status_code == 429:
                    logger.warning("Tavily API rate limit exceeded (HTTP 429).")
                    if attempt < self._max_retries:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    raise TavilyRateLimitError("Tavily API rate limit exceeded (HTTP 429).")

                if resp.status_code in TRANSIENT_STATUS_CODES:
                    logger.warning("Tavily transient HTTP error %d on attempt %d.", resp.status_code, attempt + 1)
                    if attempt < self._max_retries:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    raise TavilyResponseError(f"Tavily API transient server error: HTTP {resp.status_code}")

                # Non-transient errors (e.g. 400 Bad Request)
                error_body = resp.text[:200]
                logger.error("Tavily API request failed with HTTP %d: %s", resp.status_code, error_body)
                raise TavilyResponseError(f"Tavily API request failed with HTTP {resp.status_code}: {error_body}")

            except (httpx.TimeoutException, httpx.NetworkError) as net_err:
                last_exc = net_err
                logger.warning("Network issue connecting to Tavily on attempt %d: %s", attempt + 1, net_err)
                if attempt < self._max_retries:
                    time.sleep(0.5 * (attempt + 1))
                    continue
                raise TavilyConnectionError(f"Failed to connect to Tavily API after {self._max_retries + 1} attempts: {net_err}") from net_err

        raise TavilyConnectionError(f"Tavily search failed after {self._max_retries + 1} attempts.") from last_exc

