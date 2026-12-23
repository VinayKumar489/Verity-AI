# Phase 11.8.7 — Response & Persistence Metadata Audit

Why the UI displayed `Scheme: OTHER` and `Retrieval/Profile: LOCAL_C4 · O0`:

- **Multiple simultaneous backend defects** (NOT a display-only bug):
  1. `submit_verify_job` (`verity/api/routes/verification.py` line 324) passed `scheme=request.scheme` (`"OTHER"`) to `VerificationService.verify_answer`, instead of `scheme_ctx.effective_scheme_name` (`"Pradhan Mantri MUDRA Yojana"`).
  2. `_execute_job` (`verity/api/routes/verification.py` lines 350–359) saved `resp.model_dump()` without setting `retrieval_mode="EXTERNAL_OFFICIAL"`, `runtime_profile="EXT-OFFICIAL-V1"`, `government_level`, or `state` (whereas synchronous `POST /verify` lines 201–205 *does* set them).
  3. `VerifyResponse` defaults `retrieval_mode` to `"LOCAL_C4"` and `runtime_profile` to `None`, which `LiveReport` renders via `report.runtime_profile ?? 'O0'`.
  4. `verification_runs` persisted `query_scheme="OTHER"` and zero `external_search_logs` rows because Tavily never ran.
