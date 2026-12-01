<#
.SYNOPSIS
    Start the MedAgent FastAPI backend on localhost:8000.
.DESCRIPTION
    Resolves the repository root, uses .venv-1 if present (falling back to .venv or PATH python),
    runs optional pre-flight artifact checks, and launches Uvicorn cleanly.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$Candidates = @(
    (Join-Path $RepoRoot ".venv-1\Scripts\python.exe"),
    (Join-Path $RepoRoot ".venv\Scripts\python.exe")
)
$PythonExe = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $PythonExe) {
    $PythonExe = "python"
}

Write-Host "[MedAgent] Running pre-flight artifact & environment check..." -ForegroundColor Cyan
& $PythonExe (Join-Path $PSScriptRoot "check_setup.py") --allow-ollama-offline
if ($LASTEXITCODE -ne 0) {
    throw "Pre-flight setup check failed. Resolve missing artifacts or dependencies before starting the backend."
}

$UvicornArgs = @("-m", "uvicorn", "app.main:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) {
    $UvicornArgs += "--reload"
}

Write-Host "[MedAgent] Launching FastAPI server at http://${BindHost}:${Port}" -ForegroundColor Green
& $PythonExe @UvicornArgs
