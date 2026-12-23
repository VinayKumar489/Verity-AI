$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $ProjectRoot "Frontend"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host "=== Verity AI Local Diagnostics ==="

$apiUp = $false
$dbHealthy = $false
$feUp = $false
$ollamaUp = $false
$modelReady = $false

try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health" -TimeoutSec 2
    $apiUp = ($h.status -eq "ok")
} catch {}

try {
    $db = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health/database" -TimeoutSec 5
    $dbHealthy = ($db.status -eq "healthy")
} catch {}

try {
    $fe = Invoke-WebRequest -Uri "http://127.0.0.1:3000/" -UseBasicParsing -TimeoutSec 2
    $feUp = ($fe.StatusCode -eq 200)
} catch {}

try {
    $tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
    $ollamaUp = $true
    $modelReady = ((@($tags.models | Where-Object { $_.name -eq "qwen3:4b-instruct-2507-q4_K_M" })).Count -gt 0)
} catch {}

$corpusOk = (Test-Path (Join-Path $ProjectRoot "data\vector_store\faiss.index")) -and (Test-Path (Join-Path $ProjectRoot "data\vector_store\chunks.json"))
$nextBuildOk = Test-Path (Join-Path $FrontendDir ".next\BUILD_ID")

$osInfo = Get-CimInstance Win32_OperatingSystem
$availRamGb = [math]::Round($osInfo.FreePhysicalMemory / 1MB, 2)
$driveD = Get-PSDrive D -ErrorAction SilentlyContinue
$freeDGb = if ($driveD) { [math]::Round($driveD.Free / 1GB, 2) } else { "N/A" }

Write-Host "Frontend (:3000 HTTP)        : $feUp (build artifact present: $nextBuildOk)"
Write-Host "Backend (:8000 HTTP)         : $apiUp"
Write-Host "Database Health              : $dbHealthy"
Write-Host "Ollama (:11434)              : $ollamaUp"
Write-Host "Model qwen3:4b-instruct      : $modelReady"
Write-Host "C4 Corpus (1,114 chunks)     : $corpusOk"
Write-Host "Available Physical RAM (GB)  : $availRamGb"
Write-Host "D: Free Disk Space (GB)      : $freeDGb"
Write-Host "Verification Readiness       : $(if ($feUp -and $apiUp -and $dbHealthy -and $ollamaUp -and $modelReady -and $corpusOk -and $availRamGb -ge 2.0) { 'READY' } elseif ($ollamaUp -and $modelReady -and $corpusOk) { 'SERVERS_STOPPED_OR_LOW_RAM' } else { 'NOT_READY' })"
