# Phase 11.8.8 — Extended-Profile Numerical & Semantic Safeguards

Added two default-`False` flags to `DecisionConfig` (`verity/verification/final_decision.py`):
- `exclude_not_relevant_from_decisive_sets: bool = False`
- `require_relevant_match_for_numeric_support: bool = False`

Enabled **only** when `VerificationService` runs `EXTERNAL_OFFICIAL` (`EXT-OFFICIAL-V1`), preserving canonical `O0` `LOCAL_C4` behavior 100% unchanged:
- Passages with `C4 == NOT_RELEVANT` are excluded from `supp_ids` and `contra_ids` even if `D2` reports a numeric match or mismatch.
- A bare `D2` numeric match without a relevant supporting C4 relationship (`SUPPORTS` or `PARTIALLY_SUPPORTS`) cannot independently establish `SUPPORTED`.
