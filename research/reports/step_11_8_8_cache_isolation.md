# Phase 11.8.8 — Cache & Background Job Isolation

- `compute_dedup_key` (`verity/api/verify_jobs.py`) hashes `answer`, `scheme`, `custom_scheme_name`, `government_level`, `state`, `retrieval_mode`, and `reference_date`, preventing cross-mode or cross-scheme job collisions.
- `VerifyJobManager.create_job(...)` persists `retrieval_mode`, `custom_scheme_name`, `government_level`, and `state` in `cache/verify_jobs/<job_id>.json`.
- Historical `job-5e2c58e40e18` and database records remain unmodified; historical research caches were not deleted.
