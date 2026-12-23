# Verity AI — Phase 11.8.10: D8 Decision Failure Root Cause Report

**Verdict:** `D8 DECISION RECOVERED — READY FOR FINAL LIVE VALIDATION`  
**Failed Job:** `job-a89d270a6838` (`req-a246fc5a0338`, `600cc8a0-f430-492b-8bc3-a72102c0c71d`)

## Exact Root Cause
- **Failing File / Function / Lines:** `verity/services/verification_service.py`, `VerificationService._process_single_claim`, lines 1473–1477 (and silent catch at lines 1495–1496).
- **Root Cause:** `DecisionConfig` (`verity/verification/final_decision.py`) is `@dataclass(frozen=True)`. Phase 11.8.8 executed `ext_d_cfg = copy(active_engine.config)` followed by direct attribute mutation (`ext_d_cfg.exclude_not_relevant_from_decisive_sets = True`), which raised:
  `FrozenInstanceError: cannot assign to field 'exclude_not_relevant_from_decisive_sets'`
- **Logged Evidence (`logs/verity_backend.err.log` lines 60–61):**
  - `D8 Final decision engine failed for claim 'external-final-003-c0-adb7a33fb1b3': cannot assign to field 'exclude_not_relevant_from_decisive_sets'`
  - `D8 Final decision engine failed for claim 'external-final-003-c1-2744d1067ba1': cannot assign to field 'exclude_not_relevant_from_decisive_sets'`
- **Was D8 Invoked?** No — `FrozenInstanceError` aborted before `active_engine.evaluate_bundle(...)` was called.
- **Silent Suppression:** Lines 1495–1496 caught the exception with `logger.warning(...)` only, leaving `final_decision_model = None`, `error_message = None`, and `status = "COMPLETED"`, which caused `overall_decision = None` and `"Unknown Verdict"` in the UI.
- **Secondary Multi-Claim Bug Caught in Testing:** Shared request-scoped `ext_pool` evidence items retained `claim_id="c0"`, triggering `MismatchedClaimError` in D7 `signal_aggregator` for subsequent claims (`c1`). Fixed by cloning per-claim via `dataclasses.replace(ev, claim_id=cid, evidence_id=f"ev-{cid}-{ev.chunk_id}")`.
