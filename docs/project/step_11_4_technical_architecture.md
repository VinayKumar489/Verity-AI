# Step 11.4 — Technical Architecture

## Deployed Local Interactive Runtime
- **Frontend (`Frontend/`, Next.js `16.4.6`, React `19.2.4`):** Single-page App Router dashboard (`app/page.tsx`) with `components/live-verification.tsx` and typed API client `lib/api.ts` communicating with `http://127.0.0.1:8000` (`NEXT_PUBLIC_VERIFY_TIMEOUT_MS=1200000`).
- **Backend (`verity/api/`):** FastAPI (`create_app()`) bound to `127.0.0.1:8000` (`--workers 1`) with CORS restricted to `localhost:3000`, `127.0.0.1:3000`, `localhost:5173`, `127.0.0.1:5173`.
- **Concurrency & Error Handling:** `POST /api/v1/verify` enforces a process-local `asyncio.Lock()`, returning HTTP `429` if a verification is already running and releasing cleanly in `async with` on exceptions. Technical errors remain strictly separate from policy verdicts.
- **Verification Pipeline (`VerificationService` C4 / O0 / B7):**
  1. `C1` Claim Extraction & `C2` Classification via local Ollama (`qwen3:4b-instruct-2507-q4_K_M`, `T=0.0`, `max_tokens=4096`, `timeout=480s`).
  2. `C3` Dense FAISS Top-3 Retrieval (`intfloat/multilingual-e5-small`, 384-dim, `1,114`-chunk C4 index) with scheme isolation, runtime alias normalization, and temporal filtering (`OPT-3` hybrid BM25 disabled).
  3. `C4` Claim Matching, `C5` Evidence Ranking, `D1–D7` (NLI `cross-encoder/nli-deberta-v3-small`, consistency, temporal validation with runtime canonical metadata fallback, phase-aware contradiction analysis, source reliability, provenance), and `D8` Final Decision Aggregation (`OPT-2` disabled).
  4. Optional PostgreSQL persistence (`persist: true` / `DATABASE__PERSIST_RUNS=true`) via SQLAlchemy repositories, exposed read-only via `GET /api/v1/verifications*`.

## Architecture Distinction
The deployed interactive API uses the single-process `VerificationService` singleton (measured at `441.12s` and `96.8%` RAM for 1 claim on 15.68 GB CPU), distinct from the batch 3-process decoupled evaluation script `scripts/run_step_10_5_4_2_decoupled.py`.
