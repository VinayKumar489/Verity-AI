# Step 11.2 — Local Runtime Configuration

## Backend Environment Overrides (Preserving `configs/default.yaml` and `.env`)

- `LLM_PROVIDER=ollama`
- `OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M` (Model ID `0edcdef34593`, stored at `D:\AI_Models\Ollama`)
- `OLLAMA_TIMEOUT=480.0`
- `DATABASE__PERSIST_RUNS=true`
- `HF_HUB_OFFLINE=1`

## Active C4 Pipeline Settings

- **Corpus:** Frozen C4 (`data/vector_store`, `1,114` chunks, `384`-dim `intfloat/multilingual-e5-small`, dense FAISS top-3)
- **Verification Flags:** `OPT-2` disabled, `OPT-3` disabled, `enable_temporal_retrieval_filtering: true`, `enable_scheme_isolation: true`, `enable_runtime_scheme_alias_normalization: true`, `enable_runtime_canonical_metadata_fallback: true`, `simulate_temporal_metadata_loss: false`, external search disabled.
- **Concurrency:** Single-worker `asyncio.Lock()` in [verity/api/routes/verification.py](file:///d:/Verity%20AI/verity/api/routes/verification.py) returns HTTP `429` on overlapping `POST /api/v1/verify` calls.
- **Frontend Env ([Frontend/.env.example](file:///d:/Verity%20AI/Frontend/.env.example)):** `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`, `NEXT_PUBLIC_VERIFY_TIMEOUT_MS=1200000`.
