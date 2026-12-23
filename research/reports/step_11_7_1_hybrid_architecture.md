# Verity AI — Phase 11.7.1 Hybrid Architecture Design

- **Claim Verification (Unchanged):** Canonical `O0` (`ecc66bcea2705ef7`) using local Ollama (`qwen3:4b-instruct-2507-q4_K_M`), Frozen C4 FAISS (`1,114` chunks), `intfloat/multilingual-e5-small`, and D0–D8.
- **AI Assistant (Hybrid Provider Abstraction):**
  - **Primary Cloud Provider (`gemini`):** `GeminiClient` with explicit Flash model (e.g. `gemini-2.5-flash` / `gemini-3.6-flash`), `cache_dir="cache/gemini"`, `temperature=0.0`, `max_output_tokens=1024` (or `768–1024`).
  - **Offline Local Provider (`ollama`):** Existing `OllamaClient` (`qwen3:4b-instruct-2507-q4_K_M`), `cache_dir="cache/ollama"`.
  - **Strict No-Silent-Fallback Rule:** If the user selects `gemini` and Gemini fails (`503`/`429`/timeout), return an explicit error; never silently switch to `ollama` (and vice versa).
  - **Concurrency:** Retain `verity/api/concurrency.py` shared lock for local CPU operations (`verify` and `ollama` assistant), while keeping local retrieval (`EvidenceRetriever`) thread-safe.
