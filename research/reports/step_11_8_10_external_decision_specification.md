# Phase 11.8.10 — External Decision Specification

- **Six Factual Verdict Categories Preserved:** `SUPPORTED`, `CONTRADICTED`, `PARTIALLY_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONFLICTING_EVIDENCE`, `TEMPORALLY_UNDETERMINED`.
- **Tier 2 & `TEMPORAL_UNDETERMINED` Handling:** Official state/ministry Tier 2 sources (such as `msme.maharashtra.gov.in`, reliability `MODERATE`) with `TEMPORAL_UNDETERMINED` dates are never fabricated or upgraded to Tier 1; they produce a valid configured D8 verdict (`SUPPORTED` when corroborated by C4 + D1 + D2, with explicit temporal uncertainty warnings preserved).
- **Extended-Profile Safeguards Preserved:** `exclude_not_relevant_from_decisive_sets=True` and `require_relevant_match_for_numeric_support=True` remain active only in `EXT-OFFICIAL-V1`, leaving canonical `O0` (`False` defaults) untouched.
