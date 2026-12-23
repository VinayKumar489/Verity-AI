# Verity AI — Phase 11.8.8: Corrective Implementation Summary

**Verdict:** `CORRECTIVE IMPLEMENTATION COMPLETE — READY FOR LIVE VALIDATION`  
**Zero live API or inference calls executed.**  
**Canonical `O0` fingerprint `ecc66bcea2705ef7` and Frozen C4 corpus (`1,114` chunks) preserved.**

## Summary of Implemented Corrections
1. **Unified Sync & Async Verification Context ([verification.py](file:///D:/Verity%20AI/verity/api/routes/verification.py)):**
   - Both `POST /api/v1/verify` and `POST /api/v1/verify/jobs` now resolve `scheme_ctx = resolve_scheme_context(...)` and propagate `effective_scheme_name`, `retrieval_mode`, `custom_scheme_name`, `government_level`, and `state` into `VerificationService.verify_answer(...)` and stamp `retrieval_mode`, `runtime_profile="EXT-OFFICIAL-V1"`, `custom_scheme_name`, `government_level`, and `state` onto the response.
2. **Exclusive `EXTERNAL_OFFICIAL` Retrieval Routing ([verification_service.py](file:///D:/Verity%20AI/verity/services/verification_service.py)):**
   - When `retrieval_mode == "EXTERNAL_OFFICIAL"`, `VerificationService` **skips Local C4 FAISS retrieval completely** (`retrieve_evidence` is called `0` times, `_is_local_evidence_adequate` is bypassed, `SKIPPED_LOCAL_SUFFICIENT` is never emitted) and calls `ExternalPolicyEvidenceService.discover_pool(...)` **once per verification request** to construct a request-scoped external pool.
   - `scheme="OTHER"` under `LOCAL_C4` is rejected with HTTP `400` / `InvalidVerificationRequestError`.
3. **Cross-Scheme & Cross-State Eligibility Gate ([verification_service.py](file:///D:/Verity%20AI/verity/services/verification_service.py)):**
   - Before C4 matching, every passage in the external pool is validated for `is_external=True`, `retrieval_mode="EXTERNAL_OFFICIAL"`, `source_url`, `authority_tier <= 2`, `matches_scheme_relevance(effective_scheme_name, combined)`, and `state` (for `STATE` schemes). Unrelated passages (PM-JAY, PMAY-U, PMUY, multi-scheme budget lines from other schemes) are rejected before C4/D1/D2/D8.
4. **Extended-Profile Numerical & `NOT_RELEVANT` Safeguards ([final_decision.py](file:///D:/Verity%20AI/verity/verification/final_decision.py)):**
   - Added `exclude_not_relevant_from_decisive_sets: bool = False` and `require_relevant_match_for_numeric_support: bool = False` to `DecisionConfig` (enabled only in `EXT-OFFICIAL-V1`, leaving canonical `O0` `False` defaults untouched).
5. **Frontend `LiveReport` Metadata Display ([api.ts](file:///D:/Verity%20AI/Frontend/lib/api.ts), [live-verification.tsx](file:///D:/Verity%20AI/Frontend/components/live-verification.tsx)):**
   - Added `custom_scheme_name` to `VerifyResponse` and updated `LiveReport` to display `custom_scheme_name || query_scheme` and dynamic `runtime_profile` (`EXT-OFFICIAL-V1` vs `O0` vs `Unknown / Unavailable`).
6. **Validation:**
   - **17-suite backend regression:** **`328 passed, 0 failed, 0 skipped`** (`157.40s`), including `42` new tests in [test_step_11_8_8_external_verification_routing.py](file:///D:/Verity%20AI/tests/test_step_11_8_8_external_verification_routing.py).
   - **Frontend TypeScript & Build:** `npx tsc --noEmit` (`exit 0`), `pnpm build` (`exit 0`, Next.js `16.4.6` Turbopack).
