# Step 11.8.1 — Tavily Web Search Integration Audit

**Verdict:** `ALREADY IMPLEMENTED BUT DISABLED` *(integrated in `VerificationService`; not yet wired into `AssistantService` or Frontend UI toggle)*  
**Generated:** 2026-12-22  
**Mode:** Strictly Read-Only Audit

## 1. Key Findings

| Check | Result | Evidence |
|---|---|---|
| `TAVILY_API_KEY` configured | **`True`** *(boolean only; value never exposed)* | `get_settings().tavily_api_key` |
| `tavily` Python SDK installed | **`False`** | Not required — `TavilyClient` uses `httpx` directly |
| Existing Tavily client | **Yes** | `verity/search/tavily_client.py` (9.7 KB) |
| External retrieval pipeline | **Yes (6 modules)** | `verity/search/` (`tavily_client`, `query_builder`, `source_validator`, `document_acquirer`, `external_retriever`, `schemas`) |
| Intentionally disabled | **Yes** | `configs/default.yaml` → `search.enabled: false`; `Frontend/components/live-verification.tsx:397` → `enable_external_search: false` |
| Schemes outside frozen C4 | **Partial** | `SearchQueryBuilder` falls back to `["gov.in", "nic.in"]` when `scheme` is `None`/other; `AssistantService` restricts to 5 canonical schemes |
| Integrated with Verification | **Yes** | `VerificationService` (`enable_external_search`, PostgreSQL `external_search_logs`) |
| Integrated with AI Assistant | **No** | `AssistantService` has no Tavily/`ExternalEvidenceRetriever` calls |

## 2. Configuration Switches (`configs/default.yaml`)
- `search.enabled`: `false`
- `search.max_results`: `5`
- `search.search_depth`: `"advanced"`
- `search.timeout`: `10.0`
- `search.max_retries`: `2`
- `search.min_local_similarity_threshold`: `0.65`
- `search.tier_1_domains`: `13` official domains (`pmkisan.gov.in`, `pmjay.gov.in`, `pmay-urban.gov.in`, `pmuy.gov.in`, `scholarships.gov.in`, `pib.gov.in`, `egazette.gov.in`, `india.gov.in`, `nha.gov.in`, `education.gov.in`, `agricoop.nic.in`, `mohua.gov.in`, `mopng.gov.in`).

## 3. Research Integrity
Zero source modifications, zero live Tavily calls, zero `.env` exposure, zero TEST access, `O0` fingerprint `ecc66bcea2705ef7` preserved, all 6 frozen reference hashes match (`all_frozen_ok = true`).
