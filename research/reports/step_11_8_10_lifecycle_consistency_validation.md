# Phase 11.8.10 — Lifecycle Consistency Validation

- `status = "COMPLETED"` now strictly requires valid `final_decision` on completed claims and valid `overall_decision` when claims are extracted.
- D8 technical failure sets claim `status = "STAGE_FAILED"`, populates `error_message`, preserves retrieved evidence and D1–D7 signals for inspection, sets `VerifyResponse.status` to `"DECISION_FAILED"` or `"PARTIAL_FAILURE"`, and always releases the worker inference lock.
- Verified deterministically in `test_15_d8_exception_never_produces_completed_with_null_decision`, `test_16_partial_claim_d8_failure_produces_partial_failure_status`, and `test_17_worker_lock_released_after_d8_exception`.
