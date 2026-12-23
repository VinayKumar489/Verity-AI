# Step 11.8.2 — Extended API Contract (For Phase 11.8.3 Frontend)

## Optional Request Fields (`POST /api/v1/assistant/generate`, `/api/v1/verify`, `/api/v1/verify/jobs`)

```json
{
  "scheme": "OTHER",
  "custom_scheme_name": "PM Vishwakarma",
  "government_level": "CENTRAL",
  "state": null,
  "reference_date": "2026-12-22",
  "retrieval_mode": "EXTERNAL_OFFICIAL",
  "enable_external_search": true,
  "external_search_consent": true
}
```

## Runtime Metadata (`GET /api/v1/health/runtime`)

Exposes non-sensitive booleans & caps:
- `external_search_available` (`bool`)
- `external_search_enabled` (`bool`)
- `external_search_assistant_enabled` (`bool`)
- `external_search_verification_enabled` (`bool`)
- `tavily_configured` (`bool`)
- `supported_retrieval_modes` (`["LOCAL_C4", "EXTERNAL_OFFICIAL"]`)
- `external_search_consent_required` (`bool`)
- `external_search_max_results` (`int`)
- `external_search_max_documents` (`int`)
