# Phase 11.8.7 — Corrective Implementation Plan (For Phase 11.8.8)

**Do NOT implement during Phase 11.8.7.**

## Required Changes
1. **`verity/api/routes/verification.py` (`submit_verify_job` & `verify_answer_endpoint`):**
   - Pass `scheme=scheme_ctx.effective_scheme_name or request.scheme`, `retrieval_mode=scheme_ctx.retrieval_mode`, `custom_scheme_name=scheme_ctx.effective_scheme_name`, `government_level=scheme_ctx.government_level`, `state=scheme_ctx.state` into `service.verify_answer(...)`.
   - Stamp `resp.retrieval_mode`, `resp.runtime_profile = EXT_RUNTIME_PROFILE`, `resp.custom_scheme_name`, `resp.government_level`, `resp.state` in `_execute_job` identically to `POST /verify`.
   - Store `retrieval_mode` and `custom_scheme_name` in `VerifyJobManager.create_job(...)`.
2. **`verity/services/verification_service.py` (`verify_answer` & `_verify_single_claim`):**
   - Support explicit `retrieval_mode` (`"LOCAL_C4"` vs `"EXTERNAL_OFFICIAL"`) and `ValidatedSchemeContext` (`government_level`, `state`).
   - When `retrieval_mode == "EXTERNAL_OFFICIAL"`: **skip Local C4 FAISS completely**, invoke `ExternalPolicyEvidenceService.discover_pool(...)` directly (zero local C4 fallback!), and enforce scheme + state relevance filtering.
   - Preserve `O0` canonical behavior unchanged when `retrieval_mode == "LOCAL_C4"`.
   - Add an isolated `EXTERNAL_OFFICIAL` / cross-scheme guard so `NOT_RELEVANT` / cross-scheme passages can never be promoted to `SUPPORTED` or `CONTRADICTED` via bare numeric matches (`D2`/`D8`), keeping frozen `O0` benchmark behavior untouched.
3. **`verity/retrieval/retriever.py`:**
   - Guard against `scheme == "OTHER"` triggering unrestricted `secondary_pool` fallback outside canonical C4 schemes.
4. **Tests (`tests/test_step_11_8_8_external_verification_routing.py`):**
   - Cover all 12 invariants (exclusive `EXTERNAL_OFFICIAL` routing, zero `LOCAL_C4` fallback on acquisition failure or empty external results, cross-scheme guard blocking PM-JAY/PMAY-U/PMUY on MUDRA claims, HTTP 202 job metadata preservation, and `O0` `LOCAL_C4` preservation).
