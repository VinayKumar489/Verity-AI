param(
    [switch]$OpenBrowser
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $ProjectRoot "Frontend"
$PidFile = Join-Path $ProjectRoot ".verity_runtime_pids.json"
$LogDir = Join-Path $ProjectRoot "logs"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PythonExe = $null
foreach ($candidate in @($VenvPython, (Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source))) {
    if ($candidate -and (Test-Path $candidate)) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $candidate -c "import fastapi, uvicorn" *> $null
            if ($LASTEXITCODE -eq 0) {
                $PythonExe = $candidate
                break
            }
        } catch {}
        finally {
            $ErrorActionPreference = $prevEap
        }
    }
}
if (-not $PythonExe) {
    Write-Error "No Python interpreter with fastapi and uvicorn found (.venv or PATH python)."
}
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    Write-Error "Node.js is not on PATH. Install Node.js v22+."
}
if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
    Write-Error "pnpm is not on PATH. Install pnpm v12+."
}
if (-not (Test-Path (Join-Path $FrontendDir ".next\BUILD_ID"))) {
    Write-Error "Frontend production build (.next\BUILD_ID) is missing. Run 'cd Frontend; pnpm build' first."
}
if (-not (Test-Path (Join-Path $ProjectRoot "data\vector_store\faiss.index"))) {
    Write-Error "C4 FAISS index not found at data\vector_store\faiss.index."
}

# Check ports 8000 and 3000
foreach ($port in @(8000, 3000)) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($conn) {
        Write-Error "Port $port is already in use (PID $($conn[0].OwningProcess)). Stop the existing process or run scripts\stop_verity_ai.ps1."
    }
}

# Check Ollama availability and model
$OllamaModelsDir = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { "D:\AI_Models\Ollama" }
try {
    $tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5
    $hasModel = (@($tags.models | Where-Object { $_.name -eq "qwen3:4b-instruct-2507-q4_K_M" })).Count -gt 0
    if (-not $hasModel) {
        Write-Error "Required Ollama model 'qwen3:4b-instruct-2507-q4_K_M' is not available in Ollama."
    }
} catch {
    Write-Error "Ollama server is not reachable at http://127.0.0.1:11434. Start Ollama with OLLAMA_MODELS=$OllamaModelsDir first."
}

# Check PostgreSQL connectivity via backend helper without exposing secrets
Push-Location $ProjectRoot
try {
    & $PythonExe -c "from fastapi.testclient import TestClient; from verity.api.main import create_app; r = TestClient(create_app()).get('/api/v1/health/database'); assert r.status_code == 200 and r.json().get('status') == 'healthy', r.text"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "PostgreSQL database health check failed. Ensure PostgreSQL is running and DATABASE_URL is configured."
    }
} finally {
    Pop-Location
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Apply local canonical O0 / C4 Ollama runtime overrides (loopback-only)
$env:LLM_PROVIDER = "ollama"
$env:OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
$env:OLLAMA_TIMEOUT = "480.0"
$env:EVIDENCE__TOP_N_AFTER_RERANK = "3"
$env:EVIDENCE__COMPACT_SCHEMA = "true"
$env:VECTOR_STORE__DEFAULT_TOP_K = "3"
$env:DATABASE__PERSIST_RUNS = "true"
$env:HF_HUB_OFFLINE = "1"
$env:OLLAMA_MODELS = $OllamaModelsDir

$BackendOut = Join-Path $LogDir "verity_backend.out.log"
$BackendErr = Join-Path $LogDir "verity_backend.err.log"
$FrontendOut = Join-Path $LogDir "verity_frontend.out.log"
$FrontendErr = Join-Path $LogDir "verity_frontend.err.log"

$BackendProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m", "uvicorn", "verity.api.main:app", "--host", "127.0.0.1", "--port", "8000", "--workers", "1" `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $BackendOut `
    -RedirectStandardError $BackendErr `
    -PassThru -WindowStyle Hidden

$FrontendProc = Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/c", "pnpm start -H 127.0.0.1 -p 3000" `
    -WorkingDirectory $FrontendDir `
    -RedirectStandardOutput $FrontendOut `
    -RedirectStandardError $FrontendErr `
    -PassThru -WindowStyle Hidden

$PidState = @{
    started_at = (Get-Date).ToString("o")
    backend_pid = $BackendProc.Id
    frontend_pid = $FrontendProc.Id
    backend_url = "http://127.0.0.1:8000"
    frontend_url = "http://localhost:3000"
}
$PidState | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

# Wait for backend health
$backendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health" -TimeoutSec 2
        if ($h.status -eq "ok") { $backendReady = $true; break }
    } catch {}
    Start-Sleep -Seconds 1
}

# Wait for frontend availability
$frontendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:3000/" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) { $frontendReady = $true; break }
    } catch {}
    Start-Sleep -Seconds 1
}

if (-not ($backendReady -and $frontendReady)) {
    Write-Warning "Startup health check incomplete (backendReady=$backendReady, frontendReady=$frontendReady). Check $LogDir."
    exit 1
}

Write-Host "Verity AI started successfully (loopback-only)."
Write-Host "  Frontend : http://localhost:3000"
Write-Host "  Backend  : http://127.0.0.1:8000"
Write-Host "  PIDs     : backend=$($BackendProc.Id), frontend=$($FrontendProc.Id)"

if ($OpenBrowser) {
    Start-Process "http://localhost:3000"
}
