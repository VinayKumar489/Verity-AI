# Verity AI — Phase 11.5.6 Final Primary Runtime Profile Selection

**Selected Primary Profile:** Historical Canonical `O0` / `C4` (`ecc66bcea2705ef7`)

- **Provider & Model:** `ollama` / `qwen3:4b-instruct-2507-q4_K_M` (digest `0edcdef34593`, `temperature=0.0`, `max_output_tokens=4096`, `timeout=480.0s`).
- **Retrieval & Matcher:** `intfloat/multilingual-e5-small` (384-dim), Frozen C4 FAISS (`1,114` chunks), `top_n_after_rerank=3`, `default_top_k=3`, `compact_schema=True`.
- **Experimental Flags:** All unpromoted flags (`enable_period_aware_numerical_consistency`, `enable_evidence_grounded_numeric_precedence`, `enable_critical_claim_aggregation`, `enable_ultra_compact_evidence_matching`, `enable_deterministic_numeric_fast_path`, `enable_ultra_compact_reliability_recovery`) disabled by default.
- **Live Runtime Verification (`GET /api/v1/health/runtime`):** Confirmed `profile_id="O0"`, `reference_fingerprint="ecc66bcea2705ef7"`, `ollama_available=true`.
