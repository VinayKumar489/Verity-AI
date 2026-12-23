# Phase 11.8.10 — D8 Corrective Implementation

1. **`verity/services/verification_service.py` (`_process_single_claim`):**
   - Replaced `copy(active_engine.config)` + attribute mutation with `dataclasses.replace(active_engine.config, exclude_not_relevant_from_decisive_sets=True, require_relevant_match_for_numeric_support=True)`.
   - Cloned shared request-scoped external evidence items per claim via `dataclasses.replace(ev, claim_id=cid, evidence_id=f"ev-{cid}-{ev.chunk_id}")` so D4/D7 claim-ID isolation checks pass cleanly across multi-claim answers.
   - Replaced silent `logger.warning` suppression with explicit `STAGE_FAILED` claim status + `error_message = f"D8 final decision engine failed: [{type(d8_exc).__name__}] {d8_exc}"`.
2. **`verity/services/verification_service.py` (`verify_answer`):**
   - Added lifecycle consistency guard: if any claim has `STAGE_FAILED`/`MATCHER_FAILED`/`MATCHER_INCOMPLETE` or `final_decision is None` after `COMPLETED`, `VerifyResponse.status` is set to `"DECISION_FAILED"` (if all failed) or `"PARTIAL_FAILURE"` (if partial) instead of `"COMPLETED"`.
3. **`Frontend/components/live-verification.tsx` (`LiveReport`):**
   - When `!report.overall_decision`, displays `"Decision Unavailable"` badge and technical alert banner (*"Evidence was retrieved, but the verification decision could not be completed."*) instead of `"Unknown Verdict"`, while preserving retrieved evidence below.
