# Phase 11.8.7 — Background Job & Retrieval Routing Audit

| Stage | Behavior Observed | External Metadata Status | Defect? |
|---|---|---|---|
| Frontend -> `POST /api/v1/verify/jobs` | Sends `OTHER`, `custom_scheme_name`, `EXTERNAL_OFFICIAL`, `enable_external_search=true`, `consent=true` | Preserved | No |
| `submit_verify_job` validation & `dedup_key` | Calls `resolve_scheme_context` and `enforce_external_search_gates` | Preserved in `dedup_key` | No |
| `mgr.create_job(...)` | Persists `scheme="OTHER"`, omits `retrieval_mode` / `custom_scheme_name` | **Dropped** | Minor |
| `_run_sync()` -> `service.verify_answer(...)` | Passes `scheme=request.scheme` (`"OTHER"`) instead of `scheme_ctx.effective_scheme_name`; omits `retrieval_mode` | **Discarded** | **YES (First Critical Defect)** |
| `VerificationService._verify_single_claim` | Always runs Local C4 FAISS first; treats Tavily as fallback only when `max(sim) < 0.65` | **Ignored** | **YES (Second Critical Defect)** |
| `EvidenceRetriever._select_reference_date_aware` | `primary_pool=[]` for `"OTHER"` -> falls back to `secondary_pool` (all 1,114 C4 chunks) | Contaminated with PMAY-U, PM-JAY, PMUY | **YES (Third Critical Defect)** |
| `_execute_job()` serialization | Calls `resp.model_dump()` without setting `retrieval_mode`, `runtime_profile=EXT-OFFICIAL-V1`, `government_level`, `state` (unlike `POST /verify`) | **Defaulted to `LOCAL_C4` / `null`** | **YES (Fourth Defect)** |
