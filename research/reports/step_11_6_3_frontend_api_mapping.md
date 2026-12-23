# Verity AI — Phase 11.6.3 Frontend API Mapping

- `generateAssistantAnswer()` (`Frontend/lib/api.ts`) -> `POST /api/v1/assistant/generate`: sends `{ question, scheme, reference_date, client_request_id }`; validates `AssistantGenerateResponse` (`generated_answer`, `citations`, `generation_status`, `verification_status`, `model_identifier`, `runtime_profile`, `elapsed_seconds`, `warnings`).
- `fetchAssistantProgress(clientRequestId)` -> `GET /api/v1/assistant/progress/{client_request_id}`: polls every `2000 ms` while `generating === true`.
- Explicit handling for `HTTP 429` worker contention, `400` validation errors, `502`/`503`/`504` backend/Ollama errors, network unreachability, and `AbortController` timeouts.
