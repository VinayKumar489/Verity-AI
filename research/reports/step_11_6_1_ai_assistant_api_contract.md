# Verity AI — Phase 11.6.1 AI Assistant API Contract (Design)

## 1. `POST /api/v1/assistant/generate`
- **Concurrency:** Acquires shared `asyncio.Lock` (shared with `POST /api/v1/verify`); returns `HTTP 429` if CPU worker is busy.
- **Request Schema (`AssistantGenerateRequest`):**
  - `question: str` (min 5 chars, max 2000 chars)
  - `scheme: str` (validated against the 5 canonical schemes: `PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`)
  - `reference_date: str | None` (optional `YYYY-MM-DD`)
  - `client_request_id: str | None` (optional polling ID)
- **Response Schema (`AssistantGenerateResponse`):**
  - `request_id: str`
  - `question: str`
  - `generated_answer: str`
  - `scheme: str`
  - `reference_date: str | None`
  - `citations: list[AssistantCitation]` (`source_id`, `chunk_id`, `title`, `source_url`, `excerpt`, `published_date`, `effective_date`, `version_label`, `similarity_score`)
  - `verification_status: Literal["NOT_YET_VERIFIED"]` (never `SUPPORTED`)
  - `generation_status: Literal["GENERATED", "INSUFFICIENT_EVIDENCE", "FAILED"]`
  - `model_identifier: str` (`qwen3:4b-instruct-2507-q4_K_M`)
  - `runtime_profile: str` (`O0`)
  - `elapsed_seconds: float`
  - `warnings: list[str]`

## 2. Progress Endpoint
- **Dedicated Endpoint:** `GET /api/v1/assistant/progress/{client_request_id}` (reusing the same lightweight in-memory stage-tracking pattern as `/api/v1/verify/progress/{client_request_id}`).
- **Stages:** `Request accepted` -> `Official evidence retrieval` -> `Temporal and scheme filtering` -> `Answer generation` -> `Citation validation` -> `Completed` / `Failed`.
- Zero fabricated percentages or ETAs.
