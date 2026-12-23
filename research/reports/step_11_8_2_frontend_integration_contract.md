# Step 11.8.2 — Frontend Integration Contract (For Phase 11.8.3)

## Request Example (`EXTERNAL_OFFICIAL`, Central Scheme)
```json
{
  "question": "What toolkit incentive does PM Vishwakarma provide?",
  "scheme": "OTHER",
  "custom_scheme_name": "PM Vishwakarma",
  "government_level": "CENTRAL",
  "state": null,
  "reference_date": "2026-12-22",
  "provider": "gemini",
  "retrieval_mode": "EXTERNAL_OFFICIAL",
  "enable_external_search": true,
  "external_search_consent": true
}
```

## Response Highlights
- `runtime_profile`: `"EXT-OFFICIAL-V1"` (distinct from canonical `"O0"`)
- `retrieval_mode`: `"EXTERNAL_OFFICIAL"`
- `verification_status`: `"NOT_YET_VERIFIED"`
- `citations[].is_external`: `true`, `retrieval_provider`: `"tavily"`, `retrieval_timestamp`, `domain`, `original_url`, `final_validated_url`, `document_content_hash`
- `external_search_metadata`: `{ logical_search_calls, http_attempts, candidates_discovered, candidates_validated, documents_acquired, passages_returned, retrieval_timestamp }`.
