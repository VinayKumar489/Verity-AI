# Step 11.8.3 — Backend Contract Validation

- Clean single-run execution of the complete 15-suite backend regression matrix: **`250 passed, 0 failed, 0 skipped`** in `175.78s`.
- Confirmed `GET /api/v1/health/runtime` exposes non-sensitive booleans/caps (`external_search_available`, `external_search_enabled`, `external_search_assistant_enabled`, `external_search_verification_enabled`, `tavily_configured`, `supported_retrieval_modes`, `external_search_consent_required`, `external_search_max_results`, `external_search_max_documents`).
- Confirmed `LOCAL_C4` and `EXTERNAL_OFFICIAL` remain isolated, server flags & explicit consent are enforced independently, and `EXT-OFFICIAL-V1` is clearly separated from canonical `O0`.
- **Documented History Gap:** Existing `GET /api/v1/verifications` summary rows store `query_scheme` without dedicated `retrieval_mode`/`runtime_profile` columns; UI displays actual `query_scheme` and `ev.is_external` badges without fabricating missing historical metadata.
