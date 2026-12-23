# Step 11.7.6 — Background Verification Job Architecture

- **Endpoints:**
  - `POST /api/v1/verify/jobs` (`202 Accepted`): Validates input, checks `compute_dedup_key(answer, scheme, reference_date)` for active duplicates, enforces single-worker lock (`429` if another job is busy), persists `job-<hex>.json` (`QUEUED`), and schedules `run_serialized_inference`.
  - `GET /api/v1/verify/jobs/{job_id}`: Returns durable status (`QUEUED | RUNNING | COMPLETED | FAILED | CANCELLED | INTERRUPTED`), `stage`, `completed_claims`, `total_claims`, `elapsed_s`, `verification_id`, `worker_busy`.
  - `GET /api/v1/verify/jobs/{job_id}/result`: Returns `VerifyResponse` (`200 OK`) when `COMPLETED`, `202` while active, `409` on terminal failure/interruption.
  - `POST /api/v1/verify/jobs/{job_id}/cancel`: Cancels `QUEUED` jobs (`CANCELLED`), or returns `BROWSER_WAIT_ONLY` for in-flight synchronous `RUNNING` jobs.
- **Restart Behavior:** On startup, `VerifyJobManager` marks any leftover `QUEUED`/`RUNNING` job from a prior `pid` as `INTERRUPTED` (does not falsely claim mid-flight resume).
- **Backward Compatibility:** `POST /api/v1/verify` remains unchanged.
