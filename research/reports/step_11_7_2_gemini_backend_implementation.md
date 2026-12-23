# Step 11.7.2 — Gemini Backend Provider Implementation & Hybrid Runtime Integration

**Verdict:** `GEMINI BACKEND IMPLEMENTED — LIVE SMOKE PASSED`  
**Generated:** 2026-12-22

## 1. Summary

Implemented Gemini Cloud (`gemini-2.5-flash` initial candidate, configurable) as a selectable AI Assistant backend provider in Verity AI while preserving local `ollama` (`qwen3:4b-instruct-2507-q4_K_M`) as the existing `default_provider` and preserving the canonical `O0` claim-verification pipeline (`ecc66bcea2705ef7`) completely unchanged.

## 2. Implemented Changes

1. **Isolated Assistant Configuration (`verity/config.py`)**
   - Added `AssistantConfig` on `Settings.assistant`:
     - `default_provider = "ollama"`
     - `gemini_model = "gemini-2.5-flash"`
     - `allowed_gemini_models = ["gemini-2.5-flash", "gemini-3.6-flash", "gemini-3.8-flash"]`
     - `gemini_timeout = 60.0`
     - `gemini_max_retries = 1`
     - `gemini_cache_dir = "cache/gemini"`
     - `max_output_tokens = 640`, `temperature = 0.0`, `top_k = 5`, `candidate_pool_k = 12`
   - `settings.llm` (`qwen3:4b-instruct-2507-q4_K_M`, `temperature=0.0`) remains untouched.

2. **Gemini Client Enhancements (`verity/llm/gemini_client.py`)**
   - Accepted explicit `model`, `temperature`, `max_output_tokens`, `timeout` (`genai_types.HttpOptions(timeout=int(timeout * 1000))`), and `cache_dir` while preserving `"gemini-2.0-flash"` default for legacy no-arg `GeminiClient()` callers.
   - Added `num_predict` -> `max_output_tokens` translation in `GeminiClient.generate()` so Ollama-style token budgets are never forwarded directly to `GenerateContentConfig`.
   - Added immediate `LLMAuthenticationError` (no retry) on `401`/`403`/auth-key errors, `LLMTimeoutError` on timeouts, `GeminiQuotaExhaustedError` on daily quota `429`, bounded `503`/transient retry respecting `Retry-After`, and `last_usage` token/cache telemetry.

3. **Hybrid Assistant Service (`verity/services/assistant_service.py`)**
   - Added `provider` and `model` parameters to `AssistantService.generate_answer(...)` with strict allowlist validation (`InvalidAssistantRequestError` -> HTTP 400).
   - Added `contains_sensitive_pii(text)` guard blocking Aadhaar, PAN, IFSC, and 9–18 digit identifiers prior to cloud transmission.
   - Added `_get_provider_client(...)` lazy-caching `GeminiClient` instances per model without mutating `VerificationService.llm_client` and with **zero silent fallback** between `gemini` and `ollama`.
   - Guarded `token_usage` extraction to require a non-empty `dict`, preserving compatibility with mock clients.
   - Returned `provider`, `model_identifier`, `token_usage`, and `verification_status="NOT_YET_VERIFIED"` on `AssistantGenerateResponse`.

4. **API Route Extension (`verity/api/routes/assistant.py`)**
   - Extended `AssistantGenerateRequest` with optional `provider` and `model`.
   - Mapped `AssistantAuthError` -> HTTP 401/403 and `AssistantQuotaError` -> HTTP 429 alongside existing 400/502/503/504/429 concurrency mappings.

## 3. Validation Summary

- **Deterministic Regression Suite:** 194 passed, 0 failed, 0 skipped across 11 test modules (including 12 new tests in `tests/test_step_11_7_2_gemini_assistant.py`).
- **Live Gemini Smoke Test A (`gemini-2.5-flash` connectivity):** PASSED in 2.448s (`{"ok": true}`, 8 input tokens, 5 output tokens).
- **Live Gemini Smoke Test B (`AssistantService` PM-KISAN, `2024-06-01`):** PASSED (`COMPLETED`) in 29.728s with 2 verified Tier-1 citations (`PMK_CABINET_2019`, `PMK_2020_GUIDELINES`), 1,437 input tokens, 106 output tokens, and `verification_status="NOT_YET_VERIFIED"`.
- **Integrity:** All 6 frozen reference artifact SHA-256 hashes match (`all_frozen_ok = true`); `O0` verification configuration (`ecc66bcea2705ef7`) is unchanged.
