# Step 11.5.1 — Runtime Latency Audit

## Observed Execution Profile (`27d76238-b112-4226-94cc-000a7f68027a`)
- **Total Duration:** `626.05s` (`626,049.95 ms`).
- **Sequential Ollama LLM Calls (`5` minimum for 2 claims):**
  - `1` × C1 Claim Extraction ([extractor.py:264](file:///d:/Verity%20AI/verity/claims/extractor.py#L264))
  - `2` × C2 Claim Classification ([classifier.py:280](file:///d:/Verity%20AI/verity/claims/classifier.py#L280))
  - `2` × C4 Batched Evidence Matching across 5 passages each ([matcher.py:662](file:///d:/Verity%20AI/verity/claims/matcher.py#L662), plus optional repair `:712`)
- **Measured Single-Call Bottleneck (from `cache/ollama/f929ff65af29...json`, C4 Claim 1):**
  - Prompt tokens: `1,703` (`49.30s` prompt eval)
  - Output tokens: `640` (`204.70s` generation ≈ `3.13 tok/s` on CPU-only `qwen3:4b-instruct-2507-q4_K_M`)
  - Total for 1 C4 call: **`254.15s`** (`40.6%` of the entire 626s run!).
- **Why So Slow:** `matcher.py` defaults to `compact_schema=False` (`_MATCHER_JSON_SCHEMA`) over `top_k=5` passages, forcing Qwen3-4B on CPU to generate ~640 verbose JSON tokens per claim.
- **Uninstrumented Stages:** Per-stage sub-timings for C1, C2, C3, D1–D7, and DB persistence were not logged individually in `logs/verity_backend.*` (residual `371.90s`). No live profiling inference was run in Phase 11.5.1.
