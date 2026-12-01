<#
.SYNOPSIS
    Start the MedAgent React + Vite frontend on localhost:5173.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 5173,
    [switch]$Preview
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$FrontendDir = Join-Path $RepoRoot "frontend"

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "[MedAgent] frontend/node_modules missing — running npm install..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    try {
        npm install
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    finally {
        Pop-Location
    }
}

Push-Location $FrontendDir
try {
    if ($Preview) {
        if (-not (Test-Path (Join-Path $FrontendDir "dist\index.html"))) {
            Write-Host "[MedAgent] Building production bundle before preview..." -ForegroundColor Cyan
            npm run build
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        Write-Host "[MedAgent] Serving built UI via Vite preview at http://${BindHost}:${Port}" -ForegroundColor Green
        npx vite preview --host $BindHost --port $Port
    }
    else {
        Write-Host "[MedAgent] Starting Vite dev server at http://${BindHost}:${Port}" -ForegroundColor Green
        npx vite --host $BindHost --port $Port
    }
}
finally {
    Pop-Location
}
