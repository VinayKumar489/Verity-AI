# Step 11.1 — Backend API Audit

## Application & Configuration

Inspected [verity/api/main.py](file:///d:/Verity%20AI/verity/api/main.py), [verity/api/routes/__init__.py](file:///d:/Verity%20AI/verity/api/routes/__init__.py), [verity/api/routes/health.py](file:///d:/Verity%20AI/verity/api/routes/health.py), [verity/api/routes/verification.py](file:///d:/Verity%20AI/verity/api/routes/verification.py), [verity/api/routes/history.py](file:///d:/Verity%20AI/verity/api/routes/history.py), [verity/api/schemas.py](file:///d:/Verity%20AI/verity/api/schemas.py), [verity/services/schemas.py](file:///d:/Verity%20AI/verity/services/schemas.py), and [configs/default.yaml](file:///d:/Verity%20AI/configs/default.yaml).

- **Server:** FastAPI `create_app()` with lightweight `lifespan` (no heavy ML model loading at startup).
- **CORS Origins:** `['http://localhost:3000', 'http://localhost:5173', 'http://127.0.0.1:3000', 'http://127.0.0.1:5173']`.
- **Database Config:** `database.persist_runs: false` by default in `configs/default.yaml`; callers must pass `persist: true` (or enable config) to save runs for Verification History.
- **LLM Config:** `configs/default.yaml` sets `llm.provider: 'groq'` by default, with `ollama.model: 'qwen3:4b-instruct-2507-q4_K_M'` and `ollama.timeout: 240.0`.

## Registered Routes & Deterministic `TestClient` Results

| Method | Path | TestClient Status | Purpose |
|---|---|---|---|
| `GET` | `/` | `200 OK` | Application metadata (`Verity AI API v0.1.0`) |
| `GET` | `/health` | `200 OK` | Process liveness check |
| `GET` | `/api/v1/health` | `200 OK` | Versioned API health check |
| `GET` | `/api/v1/health/database` | `200 OK` | Returns `{"database":"connected","status":"healthy"}` |
| `POST` | `/api/v1/verify` | Registered | Executes `service.verify_answer(...)` in `asyncio.to_thread` |
| `GET` | `/api/v1/verifications` | `200 OK` | Paginated persisted verification runs |
| `GET` | `/api/v1/verifications/{verification_id}` | Registered | Single verification run detail |
| `GET` | `/api/v1/verifications/{verification_id}/claims` | Registered | Claims for a verification run |
| `GET` | `/api/v1/claims/{claim_id}/evidence` | Registered | Evidence records for a claim |
| `GET` | `/api/v1/claims/{claim_id}/signals` | Registered | Verification signals for a claim |
