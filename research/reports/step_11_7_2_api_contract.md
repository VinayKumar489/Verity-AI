# Step 11.7.2 — AI Assistant Hybrid Provider API Contract

## Endpoint: `POST /api/v1/assistant/generate`

### Request Body (`AssistantGenerateRequest`)

| Field | Type | Required | Default | Description |
|---|---|---:|---|---|
| `question` | `string` | Yes | — | Natural-language scheme question (5–2000 chars). |
| `scheme` | `string` | Yes | — | Canonical scheme name (`PM-KISAN`, `Ayushman Bharat PM-JAY`, `PM Awas Yojana Urban`, `PM Ujjwala Yojana`, `National Scholarship Portal - CSSS`). |
| `reference_date` | `string \| null` | No | `null` (defaults to today) | `YYYY-MM-DD` applicability date. |
| `provider` | `"ollama" \| "gemini" \| null` | No | `null` (`Settings.assistant.default_provider` = `"ollama"`) | Explicit assistant provider selection. |
| `model` | `string \| null` | No | `null` (provider default) | Optional model identifier; validated against `allowed_gemini_models` for `gemini`. |
| `client_request_id` | `string \| null` | No | `null` | Optional progress polling key. |

### Response Body (`AssistantGenerateResponse`)

- `request_id`: `string`
- `question`: `string`
- `generated_answer`: `string`
- `scheme`: `string`
- `reference_date`: `string`
- `citations`: `AssistantCitation[]`
- `generation_status`: `"COMPLETED" | "INSUFFICIENT_EVIDENCE"`
- `verification_status`: `"NOT_YET_VERIFIED"`
- `provider`: `"ollama" | "gemini"`
- `model_identifier`: `string`
- `runtime_profile`: `"O0"`
- `elapsed_seconds`: `float`
- `token_usage`: `dict | null` (`cache_hit`, `provider`, `model`, `input_tokens`, `output_tokens`)
- `warnings`: `string[]`

### HTTP Error Mapping

| Condition | HTTP Status |
|---|---|
| Invalid scheme/date/provider/model or PII detected before cloud call | `400 Bad Request` |
| Missing/invalid Gemini API key (`401`) | `401 Unauthorized` |
| Gemini permission denied (`403`) | `403 Forbidden` |
| Gemini quota/rate limit exceeded or inference lock busy | `429 Too Many Requests` |
| Malformed JSON or invalid citations | `502 Bad Gateway` |
| Upstream provider/model unavailable (`503`) | `503 Service Unavailable` |
| Upstream generation timeout | `504 Gateway Timeout` |
