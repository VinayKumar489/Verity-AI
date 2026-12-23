# Phase 11.8.8 — Metadata & Persistence Summary

- `VerifyResponse` (`verity/services/schemas.py`) now includes `custom_scheme_name`, `retrieval_mode`, `runtime_profile`, `government_level`, `state`, and `external_search_metadata`, and `ExternalSearchSummaryModel` includes `failure_category`.
- `VerificationService.verify_answer` populates `query_scheme = eff_scheme or scheme` (`"Pradhan Mantri MUDRA Yojana"` instead of `"OTHER"`), `retrieval_mode`, `runtime_profile`, `custom_scheme_name`, `government_level`, `state`, and `external_search_metadata` before `_handle_persistence(...)` so persisted `verification_runs` and `evidence_records` (`is_external=True`) preserve external provenance without modifying historical database records or requiring a destructive migration.
- `LiveReport` (`Frontend/components/live-verification.tsx`) displays `custom_scheme_name || query_scheme` and dynamic `runtime_profile` (`EXT-OFFICIAL-V1` vs `O0` vs `Unknown / Unavailable`).
