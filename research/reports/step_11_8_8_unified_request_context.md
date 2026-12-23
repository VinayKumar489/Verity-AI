# Phase 11.8.8 — Unified Verification Request Context

Both `POST /api/v1/verify` and `POST /api/v1/verify/jobs` use `resolve_scheme_context` and `enforce_external_search_gates` to build a single `ValidatedSchemeContext` before execution.

- `VerifyJobManager.create_job(...)` now persists `retrieval_mode`, `custom_scheme_name`, `government_level`, and `state` alongside `scheme` (`effective_scheme_name`).
- `POST /api/v1/verify/jobs` (`_run_sync`) passes `scheme=scheme_ctx.effective_scheme_name`, `retrieval_mode`, `custom_scheme_name`, `government_level`, and `state` into `VerificationService.verify_answer(...)` and stamps `retrieval_mode`, `runtime_profile=EXT-OFFICIAL-V1`, `custom_scheme_name`, `government_level`, and `state` identically to `POST /api/v1/verify`.
- `POST /api/v1/verify` retains backward-compatible `LOCAL_C4` kwargs when `is_external_mode=False`.
