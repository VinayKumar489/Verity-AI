# Verity AI — Phase 11.7.1 Security & Privacy Audit

- **Credential Isolation:** `GEMINI_API_KEY` remains backend-only in `.env`; never exposed to `Frontend/`, API responses, or logs.
- **Sensitive Data Filtering:** Before sending any question to Gemini Cloud, reject or redact personal identifiers (e.g. Aadhaar 12-digit patterns, bank account numbers, PAN, phone numbers) or block/warn so private citizen records are never transmitted to cloud APIs.
- **External Web Search:** Remains disabled (`enable_external_search=False`).
- **Cache Isolation:** Cache keys include `provider` and `model_name`, with separate `cache/gemini/` and `cache/ollama/` directories.
- **Quota & Error Handling:** Bounded retries (`max_retries=2`, short backoff on `429`/`503`), explicit `HTTP 503`/`429`/`504` responses without silent provider switching, and clear UI cloud-processing notice when `gemini` is selected.
