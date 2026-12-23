# Phase 11.8.8 — Exclusive Retrieval Mode Routing

- **`LOCAL_C4` Mode:** Executes canonical `O0` `EvidenceRetriever.retrieve_evidence(...)` against the frozen 1,114-chunk FAISS corpus (`runtime_profile="O0"`). Rejects `scheme="OTHER"`.
- **`EXTERNAL_OFFICIAL` Mode:** Skips `EvidenceRetriever.retrieve_evidence(...)` and `_is_local_evidence_adequate(...)` completely. Executes `ExternalPolicyEvidenceService.discover_pool(...)` **once per verification request** (`clean_answer` minimized query, max 5 candidates, max 2 official documents), creating a request-scoped external pool reused across all extracted claims. Zero local fallback occurs on acquisition failure or empty external results.
