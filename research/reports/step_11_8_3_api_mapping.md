# Step 11.8.3 — API Mapping (`Frontend/lib/api.ts`)

| Endpoint | Local Request (`LOCAL_C4`) | External Request (`EXTERNAL_OFFICIAL`) |
|---|---|---|
| `POST /api/v1/assistant/generate` | `question`, `scheme`, `reference_date`, `provider`, `model`, `client_request_id` | Adds `scheme: "OTHER"`, `custom_scheme_name`, `government_level`, `state`, `retrieval_mode: "EXTERNAL_OFFICIAL"`, `enable_external_search: true`, `external_search_consent: true` |
| `POST /api/v1/verify/jobs` | `answer`, `scheme`, `enable_external_search: false`, `persist`, `client_request_id` | Same extended custom/consent fields; returns `202 Accepted` with `job_id` |
| `GET /api/v1/health/runtime` | Reads `assistant_runtime` & `external_search_*` non-sensitive metadata | Drives real-time availability badge without exposing keys |
