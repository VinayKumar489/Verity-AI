# Step 11.8.1 — Tavily Hybrid Search Implementation Roadmap

1. **Step 11.8.2 (Backend Opt-In Config & Assistant Integration):**
   - Add `enable_external_search: bool = False` (experimental, default disabled) on `AssistantConfig` and `AssistantGenerateRequest`.
   - Allow optional `"Other Government Scheme"` mode in `AssistantService` when `enable_external_search=True`.
   - Invoke existing `ExternalEvidenceRetriever` with `contains_sensitive_pii` pre-check and `is_external=True` provenance tagging.
   - Keep `O0` verification (`ecc66bcea2705ef7`) and `configs/default.yaml` (`search.enabled: false`) untouched.
2. **Step 11.8.3 (Frontend Opt-In Consent & Badges):**
   - Add explicit **Allow Official Web Search (Tavily)** toggle in AI Assistant & Verify Answer (default OFF).
   - Display `External Official Source` badge on externally retrieved citations and warn that web results are not part of the frozen C4 benchmark.
3. **Step 11.8.4 (Deterministic Tests & Bounded Live Validation):**
   - Mock `httpx` responses for allowlist, SSRF, PII, rate-limit, and `is_external` badge tests; run at most 1–2 bounded live Tavily queries on a non-C4 scheme (e.g., PM Vishwakarma or PM Mudra Yojana).
