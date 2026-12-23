# 18 — Master Reproducibility Guide

## 1. Hardware & Environment
- **Host:** Intel Core i5-1235U, CPU-only, `15.679 GB` usable physical RAM (`OLLAMA_MODELS=D:\AI_Models\Ollama`).
- **Software:** Python `3.10.11`, Node.js + `pnpm`, Next.js `16.4.6` (Turbopack), React `19.2.4`, TypeScript `5.7.3`, PostgreSQL, Ollama, `google-genai 2.33.0`.
- **Models:** `qwen3:4b-instruct-2507-q4_K_M` (`0edcdef34593`), `intfloat/multilingual-e5-small` (`384`-dim), `cross-encoder/nli-deberta-v3-small`, optional `gemini-2.5-flash`.

## 2. Environment Variable Names (Values Never Printed)
- `GEMINI_API_KEY` (backend `.env` only; optional for Gemini Cloud assistant)
- `DATABASE_URL` (PostgreSQL connection)
- `OLLAMA_MODELS` (e.g., `D:\AI_Models\Ollama`)
- `NEXT_PUBLIC_API_BASE_URL` (default `http://127.0.0.1:8000`)

## 3. Startup & Shutdown Commands
- Start: `powershell -ExecutionPolicy Bypass -File scripts\start_verity_ai.ps1`
- Check: `powershell -ExecutionPolicy Bypass -File scripts\check_verity_ai.ps1`
- Stop: `powershell -ExecutionPolicy Bypass -File scripts\stop_verity_ai.ps1`

## 4. Submission Packaging Policy
- **Include:** `verity/`, `Frontend/` (source + `package.json` + `pnpm-lock.yaml`), `configs/default.yaml`, `pyproject.toml`, `scripts/`, `docs/`, `research/Verity_AI_Research_Evaluation/`, `research/Phase_12_1_Master_Consolidation/`.
- **Exclude:** `.env`, `Frontend/node_modules/`, `Frontend/.next/`, `.venv/`, `__pycache__/`, `logs/`, `cache/`, raw PostgreSQL dumps, and third-party model weights (`D:\AI_Models\Ollama`).
