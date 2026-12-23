# Step 11.3 — Runtime Stabilization Report

## Observed Resource Footprint

- **Hardware:** HP 15s-fq5xxx, Intel Core i5-1235U, 15.68 GB usable RAM, CPU-only inference.
- **Live Verification Measurement (Phase 11.2):** `441.12s` for a 1-claim PM-KISAN verification; available RAM dropped from `2.81 GB` (`83.3%` used) to `0.54 GB` (`96.8%` used).

## Architecture Assessment (`VerificationService` vs. `scripts/run_step_10_5_4_2_decoupled.py`)

- `scripts/run_step_10_5_4_2_decoupled.py` achieves lower peak RAM in batch evaluation by running 3 separate OS processes (C1/C2 -> C3 subprocess -> C4–D8).
- Converting the interactive FastAPI `VerificationService` into a 3-process disk-serialized pipeline would introduce material architectural risk and startup latency per request without changing the underlying hardware limit.
- **Chosen Stabilization Strategy:** Preserve the verified `VerificationService` singleton, enforce a **single-worker process-local `asyncio.Lock()`** in [verity/api/routes/verification.py](file:///d:/Verity%20AI/verity/api/routes/verification.py) (returning HTTP `429` on overlapping requests, verified to release cleanly after 400/500 exceptions), and serve the frontend via **`pnpm start -p 3000`** (production build) instead of `next dev`.
- **Important Caveat:** `asyncio.Lock()` protects a single Uvicorn worker process only; run Uvicorn with 1 worker (`--workers 1` / default). Browser cancellation aborts the client fetch but does not terminate an in-flight Ollama generation call on the server.
