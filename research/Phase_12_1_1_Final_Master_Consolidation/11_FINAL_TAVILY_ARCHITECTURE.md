# 11 — Final Tavily External Retrieval Architecture (`EXT-OFFICIAL-V1`)

- **Default Posture:** Disabled by default in `configs/default.yaml` (`search.enabled=false`); activated via runtime env overrides (`SEARCH__ENABLED=true`, `SEARCH__ASSISTANT_ENABLED=true`, `SEARCH__VERIFICATION_ENABLED=true`) and explicit per-request `external_search_consent=true`.
- **Pipeline (`verity/search/`):**
  1. `scheme_validation.py`: Validates `OTHER` + `custom_scheme_name`, `government_level` (`CENTRAL`/`STATE`), Indian state/UT, blocks PII/URLs/search operators, enforces `extract_distinctive_scheme_tokens` (stripping generic welfare terms and requiring exact alphanumeric scheme code match).
  2. `external_policy_service.py`: Enforces `max_search_requests_per_operation=1`, builds minimized query (<=240 chars), runs `ExternalEvidenceRetriever.discover_and_retrieve`, stamps external provenance immutably via `dataclasses.replace(ev, metadata=...)`.
  3. `source_validator.py`: Enforces `gov.in`/`nic.in` boundary allowlist, blocks private/loopback/metadata IPs & suspicious paths/extensions, validates scheme relevance.
  4. `document_acquirer.py`: Performs DNS SSRF pre-flight, manual redirect loop (<=3 hops, domain-checked at each hop), `25 MiB` (`26,214,400` bytes) streaming byte cap, `%PDF-` magic-header validation, `MAX_PDF_PAGES=250`, and strict TLS verification (`verify=False` never used).
  5. `external_retriever.py`: Chunks acquired docs (`512`/`64`), embeds with shared `multilingual-e5-small` singleton into a temporary request-scoped `VectorStore` (never persisted to C4 FAISS).
