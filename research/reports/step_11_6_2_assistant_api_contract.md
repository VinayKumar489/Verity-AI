# Verity AI — Phase 11.6.2 AI Assistant API Contract

- **`POST /api/v1/assistant/generate`**
  - Request: `question` (5–2000 chars), `scheme` (one of 5 canonical schemes), `reference_date` (optional `YYYY-MM-DD`, defaults to current date with warning), `client_request_id` (optional).
  - Response: `request_id`, `question`, `generated_answer`, `scheme`, `reference_date`, `citations[]`, `generation_status` (`COMPLETED | INSUFFICIENT_EVIDENCE | GENERATION_FAILED`), `verification_status` (`NOT_YET_VERIFIED`), `model_identifier`, `runtime_profile` (`O0`), `elapsed_seconds`, `warnings[]`.
  - Errors: `400` invalid input/scheme/date, `429` worker busy, `502` malformed/ungrounded LLM output, `503` Ollama unavailable, `504` timeout.
- **`GET /api/v1/assistant/progress/{client_request_id}`**
  - Exposes real stages (`Request accepted`, `Official evidence retrieval`, `Temporal and source validation`, `Answer generation`, `Citation validation`, `Completed`, `Failed`), `elapsed_s`, `worker_busy`, with bounded retention (`_MAX_PROGRESS_RECORDS = 100`).
