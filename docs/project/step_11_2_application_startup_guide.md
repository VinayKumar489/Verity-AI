# Step 11.2 — Application Startup Guide (Verified Commands)

## 1. Python Environment

```powershell
cd "D:\Verity AI"
.\.venv\Scripts\Activate.ps1
```

## 2. Ollama (Local Model Storage)

Verify Ollama is serving `qwen3:4b-instruct-2507-q4_K_M` (`OLLAMA_MODELS=D:\AI_Models\Ollama`):

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

## 3. Start Local FastAPI Backend

```powershell
$env:LLM_PROVIDER='ollama'
$env:OLLAMA_MODEL='qwen3:4b-instruct-2507-q4_K_M'
$env:OLLAMA_TIMEOUT='480.0'
$env:DATABASE__PERSIST_RUNS='true'
$env:HF_HUB_OFFLINE='1'
python -m uvicorn verity.api.main:app --host 127.0.0.1 --port 8000
```

## 4. Frontend Validation, Build & Startup

```powershell
cd "D:\Verity AI\Frontend"
pnpm exec tsc --noEmit
pnpm build
pnpm start -p 3000
```
*(For development hot-reload, run `pnpm dev -p 3000`.)*

## 5. Run Backend Synthetic Integration Tests

```powershell
cd "D:\Verity AI"
python -m pytest tests/test_api_integration_step_11_2.py -v
```

## 6. Stop Application Safely

Press `Ctrl+C` in both the Uvicorn and Next.js terminals.
