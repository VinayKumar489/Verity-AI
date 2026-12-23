# Step 11.7.2 — Provider & Cache Isolation Report

## 1. Provider Isolation

- `AssistantService` maintains a lazy per-model cache `_gemini_clients: dict[str, GeminiClient]` separate from `VerificationService.llm_client`.
- Claim verification (`POST /api/v1/verify`) continues to use `Settings.llm` (`ollama`, `qwen3:4b-instruct-2507-q4_K_M`, `temperature=0.0`) with canonical `O0` fingerprint `ecc66bcea2705ef7`.
- No silent fallback is permitted: if `provider="gemini"` fails (auth, quota, timeout, 503, malformed output), the error is surfaced to the caller and `ollama` is never invoked.

## 2. Cache Isolation

- Gemini assistant responses are cached in `cache/gemini` (configured via `Settings.assistant.gemini_cache_dir`), isolated from Ollama verification cache (`cache/`).
- `GeminiClient._make_cache_key` computes SHA-256 over `provider="gemini"`, `model`, `temperature`, `prompt`, `json_mode`, `response_schema`, `system_instruction`, and translated `extra_params` (`max_output_tokens`).
- Verified deterministically in `tests/test_step_11_7_2_gemini_assistant.py::test_gemini_client_translates_num_predict_and_isolates_cache`:
  - Identical `(gemini-2.5-flash, num_predict=512)` call returns `cache_hit=True` without invoking `models.generate_content` a second time.
  - Switching model to `gemini-3.6-flash` misses the cache and invokes `models.generate_content` cleanly.
