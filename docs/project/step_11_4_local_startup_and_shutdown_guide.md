# Step 11.4 — Local Startup and Shutdown Guide

## Prerequisites
- PostgreSQL running and `DATABASE_URL` configured in `.env`.
- Ollama running at `http://127.0.0.1:11434` with `OLLAMA_MODELS=D:\AI_Models\Ollama` and `qwen3:4b-instruct-2507-q4_K_M`.
- Python environment with `fastapi` and `uvicorn` (auto-detected by launcher).
- Frontend production build present (`Frontend\.next\BUILD_ID`, Next.js `16.4.6`).

## Automated Startup, Diagnostics & Shutdown

- **Start (Loopback-Only):** `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1` (add `-OpenBrowser` to launch `http://localhost:3000`).
- **Diagnostics:** `powershell -ExecutionPolicy Bypass -File scripts\check_verity_ai.ps1`
- **Stop (Owned Processes Only):** `powershell -ExecutionPolicy Bypass -File scripts\stop_verity_ai.ps1` (preserves PostgreSQL and Ollama).

## Manual Fallback
- **Backend:** Set `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M`, `OLLAMA_TIMEOUT=480.0`, `DATABASE__PERSIST_RUNS=true`, `HF_HUB_OFFLINE=1`, then run `python -m uvicorn verity.api.main:app --host 127.0.0.1 --port 8000 --workers 1`.
- **Frontend:** `cd Frontend; pnpm start -H 127.0.0.1 -p 3000`.
