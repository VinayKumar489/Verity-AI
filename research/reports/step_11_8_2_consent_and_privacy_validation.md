# Step 11.8.2 — Consent and Privacy Validation

- **Server Gates:** `search.enabled`, `search.assistant_enabled`, and `search.verification_enabled` all default to `false`.
- **Explicit Consent:** `require_explicit_consent: true` enforces `external_search_consent=true` (`HTTP 403` when omitted).
- **Pre-Flight PII Blocking (`contains_sensitive_info`):** Blocks Aadhaar (12-digit), PAN, IFSC, bank/long numeric IDs (9–18 digits), Indian mobile numbers, emails, and credential-like tokens (`api_key`, `password`, `bearer`, `tvly-`, `AIza`) before any network call (`HTTP 400`).
- **Minimized Queries:** `build_minimized_query()` truncates to concise policy tokens (`<=240` chars), never sending complete user answers to Tavily.
- **Offline Notice:** Selecting `ollama` with `EXTERNAL_OFFICIAL` emits an explicit warning that external web search used network access and was not completely offline.
