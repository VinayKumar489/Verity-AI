# Step 11.8.1 — Security and Provenance Audit

## Existing Safeguards Already Present in `verity/search/`
- **Credential Protection:** `mask_api_key()` prevents raw `TAVILY_API_KEY` values from entering logs; key read server-side via `get_settings().tavily_api_key`.
- **SSRF & Network Safety (`source_validator.py`):** Blocks private, loopback, link-local, reserved, multicast, and non-global IPv4/IPv6 addresses, plus `check_dns_resolution_safety(host)`.
- **File & Content Safety:** Blocks dangerous extensions (`.exe`, `.sh`, `.zip`, `.js`, etc.) and suspicious path keywords (`blog`, `wp-content`, `forum`, `opinion`, `affiliate`, `ad`).
- **Provenance & Audit Trail:** `persistence_coordinator.py` records external searches in PostgreSQL `external_search_logs` (`provider="tavily"`, `query_text`, `trigger_reason`, `candidates_discovered`, `documents_acquired`, `search_status`).

## Additional Safeguards Required Before Enabling
1. **Explicit User Consent:** Opt-in UI toggle with cloud-egress notice (off by default).
2. **PII Pre-Flight Guard:** Reuse `contains_sensitive_pii()` before sending any query string to Tavily.
3. **Prompt-Injection Defense:** Wrap externally fetched passages in `<EVIDENCE is_external="true">...</EVIDENCE>` as untrusted data.
4. **Separate Cache Namespace:** Store external retrieval caches separately from `cache/gemini/` and never index into frozen `data/vector_store/`.
