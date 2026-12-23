# Phase 11.8.8 — External Failure & Abstention Semantics

- When `EXTERNAL_OFFICIAL` discovery or acquisition fails (`ACQUISITION_FAILED`, `SEARCH_UNAVAILABLE`, etc.), `external_search.status` and `external_search_metadata.failure_category` record the exact technical failure category while returning `NO_EVIDENCE_FOUND` / `INSUFFICIENT_EVIDENCE` with zero fabricated citations and zero local C4 fallback.
- `SKIPPED_LOCAL_SUFFICIENT` is never returned for `EXTERNAL_OFFICIAL` requests.
- `VerificationService` always releases the worker inference lock cleanly on error.
