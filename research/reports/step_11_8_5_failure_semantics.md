# Phase 11.8.5 — Failure Semantics Specification

Technical failures remain strictly separate from canonical `O0`'s six factual verification verdicts.

| `ExternalSearchSummary.status` | `failure_category` | Behavior |
|---|---|---|
| `NO_CANDIDATES_FOUND` | `null` (`INSUFFICIENT_EVIDENCE`) | Abstain, 0 citations, 0 LLM calls |
| `NO_VALID_GOV_SOURCES` | `null` (`INSUFFICIENT_EVIDENCE`) | Abstain, 0 citations, 0 LLM calls |
| `ACQUISITION_FAILED` | `DOCUMENT_ACQUISITION_FAILED` | Abstain with explicit download-failure message, 0 citations, 0 LLM calls |
| `CHUNKING_FAILED` / `EMBEDDING_ERROR` | `DOCUMENT_PROCESSING_FAILED` | Separate technical failure category |
| `AUTH_ERROR` | `SEARCH_AUTHENTICATION_FAILED` | Mapped to HTTP 401/403 (`AssistantAuthError`) |
| `RATE_LIMITED` | `SEARCH_QUOTA_EXCEEDED` | Mapped to HTTP 429 (`AssistantQuotaError`) |
| `CONNECTION_ERROR` / `API_ERROR` / `NOT_CONFIGURED` | `SEARCH_UNAVAILABLE` | Mapped to HTTP 503/504 (`AssistantTimeoutError` / `AssistantUnavailableError`) |

All early `INSUFFICIENT_EVIDENCE` returns preserve `retrieval_mode="EXTERNAL_OFFICIAL"`, `runtime_profile="EXT-OFFICIAL-V1"`, `government_level`, `state`, `external_search_metadata`, and `failure_category`.
