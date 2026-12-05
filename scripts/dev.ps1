# Starts the API, the worker and the Vite dev server in three PowerShell windows.
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root "backend"
$py = Join-Path $backend ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Creating backend virtualenv..."
    python -m venv (Join-Path $backend ".venv")
    & $py -m pip install --upgrade pip
    & $py -m pip install -e "$backend[dev]"
}
if (-not (Test-Path (Join-Path $root "frontend\node_modules"))) {
    Push-Location (Join-Path $root "frontend"); npm install; Pop-Location
}
& $py -m image_creator.cli init-db

Start-Process powershell -WorkingDirectory $backend -ArgumentList "-NoExit", "-Command", "& '$py' -m uvicorn image_creator.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir image_creator"
Start-Process powershell -WorkingDirectory $backend -ArgumentList "-NoExit", "-Command", "& '$py' -m image_creator.worker"
Start-Process powershell -WorkingDirectory (Join-Path $root "frontend") -ArgumentList "-NoExit", "-Command", "npm run dev"

Write-Host ""
Write-Host "UI:       http://localhost:5173"
Write-Host "API docs: http://127.0.0.1:8000/api/docs"
Write-Host "No API key yet? Run:  backend\.venv\Scripts\image-creator keys create --name browser"
