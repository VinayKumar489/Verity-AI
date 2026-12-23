# Step 11.1 — Frontend-Backend API Contract

## Authoritative Verification Endpoint: `POST /api/v1/verify`

### Request (`VerifyRequest` in [verity/services/schemas.py](file:///d:/Verity%20AI/verity/services/schemas.py))

| Backend Field | Type | Required | Frontend Mapping (`Frontend/lib/api.ts`) |
|---|---|---|---|
| `answer` | `string` (min 5 chars) | Yes | Map from `input.answer` |
| `scheme` | `string \| null` | No | Optional scheme selector (or `null` for auto-detection) |
| `reference_date` | `string \| null` (`YYYY-MM-DD`) | No | Optional reference date input |
| `source_answer_id` | `string \| null` | No | Optional run/title identifier |
| `enable_external_search` | `boolean \| null` | No | Map from `input.include_live_search` |
| `persist` | `boolean \| null` | No | Set `true` for demo runs so Verification History populates |

*Note:* `title`, `question`, and `generate_answer` from the current frontend payload are **not** accepted by `VerifyRequest`.

### Response (`VerifyResponse` in [verity/services/schemas.py](file:///d:/Verity%20AI/verity/services/schemas.py))

- Top-level: `request_id`, `answer_id`, `query_scheme`, `reference_date`, `claim_count`, `claims[]`, `summary`, `status`, `processing_time_ms`, `external_search_attempted`, `limitations[]`, `created_at`, `overall_decision`, `verification_id`, `persistence_status`, `persistence_error`.
- Per-claim (`ClaimVerificationResult`): `claim_id`, `claim_text`, `claim_index`, `status`, `classification`, `evidence_count`, `ranked_evidence[]`, `nli_results[]`, `consistency_results[]`, `temporal_results[]`, `contradiction_analysis`, `source_reliability[]`, `provenance_validation[]`, `synthesis`, `final_decision`, `provenance_trail[]`, `external_search`, `error_message`.

## Verdict Taxonomy Mapping

| Backend `final_decision.category` | Recommended Frontend Display |
|---|---|
| `SUPPORTED` | Supported (`supported`) |
| `CONTRADICTED` | Contradicted (`contradicted`) |
| `PARTIALLY_SUPPORTED` | Partially Supported (`mixed` / `partially_supported`) |
| `INSUFFICIENT_EVIDENCE` | Insufficient Evidence (`insufficient_evidence`) |
| `CONFLICTING_EVIDENCE` | Conflicting Evidence (`conflicting_evidence` — distinct from `mixed`) |
| `TEMPORALLY_UNDETERMINED` | Temporally Undetermined (`temporally_undetermined`) |

## History Endpoints (`GET /api/v1/verifications*`)

- `GET /api/v1/verifications` -> `VerificationListResponse` (`items[]` of `VerificationRunSummaryResponse`).
- `GET /api/v1/verifications/{verification_id}` -> `VerificationRunDetailResponse`.
- `GET /api/v1/verifications/{verification_id}/claims` -> `list[ClaimHistoryResponse]`.
- `GET /api/v1/claims/{claim_id}/evidence` -> `list[EvidenceHistoryResponse]`.
