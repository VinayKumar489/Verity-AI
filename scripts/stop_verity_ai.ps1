$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $ProjectRoot ".verity_runtime_pids.json"

if (-not (Test-Path $PidFile)) {
    Write-Host "No launcher PID file found at $PidFile. No Verity AI launcher processes to stop."
    exit 0
}

$state = Get-Content -Path $PidFile -Raw | ConvertFrom-Json
$incomplete = $false

foreach ($entry in @(
    @{ Name = "Frontend"; ProcId = $state.frontend_pid },
    @{ Name = "Backend"; ProcId = $state.backend_pid }
)) {
    if ($null -eq $entry.ProcId) { continue }
    $proc = Get-Process -Id $entry.ProcId -ErrorAction SilentlyContinue
    if ($proc) {
        try {
            # Stop process tree for cmd.exe/next-server or uvicorn
            $null = & taskkill /PID $entry.ProcId /T /F 2>&1
            Write-Host "Stopped $($entry.Name) process tree (PID $($entry.ProcId))."
        } catch {
            Write-Warning "Failed to stop $($entry.Name) (PID $($entry.ProcId)): $_"
            $incomplete = $true
        }
    } else {
        Write-Host "$($entry.Name) (PID $($entry.ProcId)) is already stopped."
    }
}

if (-not $incomplete) {
    Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host "Verity AI launcher processes stopped cleanly. PostgreSQL and Ollama were preserved."
} else {
    Write-Warning "Shutdown incomplete; check remaining processes."
    exit 1
}
