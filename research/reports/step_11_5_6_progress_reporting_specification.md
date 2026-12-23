# Verity AI — Phase 11.5.6 Progress Reporting Specification

- **Endpoints:** `GET /api/v1/verify/progress` and `GET /api/v1/verify/progress/{client_request_id}`.
- **Exposed Real Stages:** `Request accepted`, `Claim extraction`, `Claim classification`, `Official evidence retrieval`, `Evidence matching`, `Numerical and temporal validation`, `Final decision generation`, `Database persistence`, `Completed`, `Failed`.
- **Fields:** `client_request_id`, `active`, `stage`, `completed_claims`, `total_claims`, `elapsed_s`, `error`, `worker_busy`.
- **Honesty Guarantee:** Zero fabricated percentages or ETAs; single-worker `_verification_lock` returns HTTP `429` if concurrent requests are submitted.
