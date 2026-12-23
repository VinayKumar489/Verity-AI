# Verity AI — Verified Application Startup Guide

Verified directly against [start_verity_ai.ps1](file:///D:/Verity%20AI/scripts/start_verity_ai.ps1), [stop_verity_ai.ps1](file:///D:/Verity%20AI/scripts/stop_verity_ai.ps1), and [check_verity_ai.ps1](file:///D:/Verity%20AI/scripts/check_verity_ai.ps1).

## A. Start Normal Local `LOCAL_C4` (`O0`) Mode
```powershell
cd "D:\Verity AI"
.\scripts\start_verity_ai.ps1
```
*(Sets `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M`, `EVIDENCE__TOP_N_AFTER_RERANK=3`, `EVIDENCE__COMPACT_SCHEMA=true`, `VECTOR_STORE__DEFAULT_TOP_K=3`, `DATABASE__PERSIST_RUNS=true`, `HF_HUB_OFFLINE=1`, leaving `SEARCH__ENABLED` at its default `false`.)*

## B. Start Extended Tavily-Enabled Mode (`EXTERNAL_OFFICIAL`)
Confirmed in `scripts/start_verity_ai.ps1`: the launcher **does not overwrite** `SEARCH__*` env vars, so session-scoped PowerShell overrides set beforehand are inherited by `uvicorn`:
```powershell
cd "D:\Verity AI"
$env:SEARCH__ENABLED = "true"
$env:SEARCH__ASSISTANT_ENABLED = "true"
$env:SEARCH__VERIFICATION_ENABLED = "true"
.\scripts\start_verity_ai.ps1
```

## C. Check Service Health
```powershell
.\scripts\check_verity_ai.ps1
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health/runtime"
```

## D. Check External Search Availability
Confirm `external_search_available: true`, `external_search_enabled: true`, `tavily_configured: true`, and `profile_id: "O0"` in `GET http://127.0.0.1:8000/api/v1/health/runtime`.

## E. Monitor Active Verification Jobs
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/verify/jobs/<job_id>"
```

## F. Safely Stop Application Services
```powershell
cd "D:\Verity AI"
.\scripts\stop_verity_ai.ps1
```
*(Stops backend and frontend process trees while preserving PostgreSQL and Ollama.)*
