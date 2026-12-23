# Verity AI — Phase 11.8.4: Extended Mode (`EXTERNAL_OFFICIAL`) Startup Guide

By default, `configs/default.yaml` keeps `search.enabled: false` so the frozen `O0` / `LOCAL_C4` configuration remains unchanged.

To enable `EXTERNAL_OFFICIAL` temporarily in a **single PowerShell session** (without modifying `configs/default.yaml` or `.env`):

```powershell
# Activate existing virtual environment
& "D:\Verity AI\.venv\Scripts\Activate.ps1"

# Process-scoped overrides only (requires TAVILY_API_KEY already in .env)
$env:SEARCH__ENABLED = "true"
$env:SEARCH__ASSISTANT_ENABLED = "true"
$env:SEARCH__VERIFICATION_ENABLED = "true"

# Start FastAPI backend on localhost
uvicorn verity.api.main:app --host 127.0.0.1 --port 8000
```

Verify active runtime flags (in a second PowerShell window):

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health/runtime" | ConvertTo-Json -Depth 5
```

Expected fields:
- `external_search_available: true`
- `external_search_enabled: true`
- `external_search_assistant_enabled: true`
- `external_search_verification_enabled: true`
- `tavily_configured: true`
- `external_search_consent_required: true`
- `profile_id: "O0"`
- `reference_fingerprint: "ecc66bcea2705ef7"`

> **Note:** Until `FrozenInstanceError` (`verity/search/external_policy_service.py`) and the `[WinError 10051]` / 15 MB acquisition limits (`verity/search/document_acquirer.py`) are fixed in Phase 11.8.5, live `EXTERNAL_OFFICIAL` calls will hit those documented failures.
