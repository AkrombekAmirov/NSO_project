<#
.SYNOPSIS
    1-Click Operator Launcher for NSO Quant Alpha + BTC Order Flow Unified System (SHADOW MODE).
.DESCRIPTION
    1. Verifies the local Python virtual environment (.\venv\Scripts\python.exe).
    2. Validates the SHA-256 artifact contract (btc_alpha_factory/results/leaderboard.json).
    3. Launches the headless trading daemon in safe SHADOW mode (PORTFOLIO_B) in a separate window.
    4. Launches the Institutional Dark Operator Control Center GUI.
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot "venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "[ERROR] Virtual environment not found at: $VenvPython" -ForegroundColor Red
    exit 1
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " NSO QUANT ALPHA + BTC ORDER FLOW — SHADOW SYSTEM LAUNCHER" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

Write-Host "[1/3] Validating SHA-256 Artifact Contract..." -ForegroundColor Yellow
& $VenvPython "btc_alpha_factory\main.py" validate-contract
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Artifact contract validation FAILED. Aborting launch." -ForegroundColor Red
    exit 1
}

Write-Host "[2/3] Launching Headless Engine Daemon (SHADOW | PORTFOLIO_B) in background window..." -ForegroundColor Yellow
Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "src.live.engine_daemon", "--mode", "SHADOW", "--portfolio", "PORTFOLIO_B" `
    -WorkingDirectory $RepoRoot `
    -WindowStyle Normal

Start-Sleep -Seconds 2

Write-Host "[3/3] Launching Institutional Operator Control Center GUI..." -ForegroundColor Green
& $VenvPython "src\gui\control_center.py"
