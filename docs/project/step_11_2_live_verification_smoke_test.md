# Step 11.2 — Live Verification Smoke Test

## Scope & Limitation

Executed against the running Next.js production server (`http://localhost:3000`) and FastAPI backend (`http://127.0.0.1:8000`) using local Ollama (`qwen3:4b-instruct-2507-q4_K_M`), the frozen 1,114-chunk C4 corpus, external search disabled, and PostgreSQL persistence enabled. Interactive Chrome DevTools automation could not attach (`DevToolsActivePort` not active), so the live request was executed via `httpx` against the running stack.

## Observed Results

- **Frontend (`GET http://localhost:3000/`):** `200 OK` (`28,863` bytes, `VerityAI` rendered).
- **Backend Health:** `GET /api/v1/health` -> `200 OK`; `GET /api/v1/health/database` -> `200 OK` (`{"database":"connected","status":"healthy"}`).
- **Demonstration Claim (`POST /api/v1/verify`):**
  - Input: `"Under PM-KISAN, eligible farmer families receive financial benefit support of Rs. 6,000 per year."` (`scheme: "PM-KISAN"`, `enable_external_search: false`, `persist: true`).
  - Status: `200 OK` in `441.12s`.
  - Request ID: `req-f88acc01d5af` | Saved Run ID: `e40c670f-c76e-4896-b137-7d90079e8d91` | Persistence: `PERSISTED`.
  - Verdict: `SUPPORTED` (`decision_strength: 0.75`, `1` claim).
  - Retrieved Evidence: 3 official C4 passages (`pib.gov.in` PRID=1573024 `sim=0.9218`, `pib.gov.in` PRID=2292437 `sim=0.8904`, `pmkisan.gov.in` Revised Operational Guidelines `sim=0.8736`).
- **History Persistence (`GET /api/v1/verifications?limit=5`):** Confirmed `total: 4`, latest ID `e40c670f-c76e-4896-b137-7d90079e8d91`.
- **Memory:** Available RAM moved from `2.81 GB` (`83.3%` used) before verification to `0.54 GB` (`96.8%` used) immediately after completion.
