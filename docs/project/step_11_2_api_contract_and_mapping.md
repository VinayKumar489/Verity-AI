# Step 11.2 — API Contract and Mapping

## Verification Endpoint: `POST /api/v1/verify`

Implemented in [Frontend/lib/api.ts](file:///d:/Verity%20AI/Frontend/lib/api.ts) and [verity/api/routes/verification.py](file:///d:/Verity%20AI/verity/api/routes/verification.py):

- **Request (`VerifyRequest`):** `{ answer, scheme, reference_date, source_answer_id, enable_external_search: false, persist: true }`. Legacy fields (`title`, `question`, `generate_answer`, `include_live_search`) are no longer sent.
- **Canonical Schemes:** `PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS` (plus `null` for auto-detection).
- **Verdict Taxonomy Mapping:**
  - `SUPPORTED` -> Supported
  - `CONTRADICTED` -> Contradicted
  - `PARTIALLY_SUPPORTED` -> Partially Supported
  - `INSUFFICIENT_EVIDENCE` -> Insufficient Evidence
  - `CONFLICTING_EVIDENCE` -> Conflicting Evidence (never mapped to Partially Supported)
  - `TEMPORALLY_UNDETERMINED` -> Temporally Undetermined (never mapped to Contradicted)
  - Any unexpected value -> `UNKNOWN` compatibility badge (never mapped to `INSUFFICIENT_EVIDENCE`).
- **Error Separation:** HTTP `400`/`422`/`429`/`500`/`502`, network failures, and `AbortError` timeouts render as explicit Request Errors, never as policy verdicts.

## History & Health Endpoints

- `GET /api/v1/health`, `GET /api/v1/health/database` -> Overview status cards.
- `GET /api/v1/verifications`, `GET /api/v1/verifications/{id}`, `GET /api/v1/verifications/{id}/claims`, `GET /api/v1/claims/{id}/evidence` -> Overview recent runs, Verification History, Evidence Explorer, and Analytics live run count.
