# Step 11.7.5 — Frontend Reliability Audit

## Observed Behavior
- **Gemini Selection, Structured Rendering, Citation Cards, Handoff:** All functioned properly (`26.4s` generation, `3` citations, `Not Yet Verified` preserved, `asst-asst-5c19f549b8e7` handed off to Verify Answer).
- **Worker Lock & Timeout:** Run 1 (`0d22b86d...`) exceeded the `1200s` browser timeout (`1424.72s` backend wall time); the browser aborted its HTTP wait while the backend continued and cleanly released the worker lock (`worker_busy=false`) upon completion. Run 2 (`9d909c52...`) then replayed from warmed caches in `2.93s`.

## Recommended Durable Background-Job Architecture
1. **Async Job Submission (`202 Accepted`):** Return `{ job_id, client_request_id }` immediately from `POST /api/v1/verify` (or an async `/verify/jobs` endpoint) while running `VerificationService` in the single-worker background coordinator.
2. **Result Recovery Polling:** Poll `GET /api/v1/verify/progress/{client_request_id}` (and `GET /api/v1/verifications/{id}` once `completed=true`) so browser timeouts never orphan or force re-submission of a `1400s` multi-claim run.
3. **Preserve Worker Safety:** Keep `run_serialized_inference` single-worker lock (`HTTP 429` when busy) intact.
