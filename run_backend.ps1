# Helper script to reliably start the backend from the project root
# Usage: open PowerShell and run: .\run_backend.ps1

# Determine the script location (project root) and switch there
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

# Activate the virtual environment (works for venv created at ./venv)
if (Test-Path .\venv\Scripts\Activate.ps1) {
    & .\venv\Scripts\Activate.ps1
} else {
    Write-Host "Warning: .\venv\Scripts\Activate.ps1 not found. Make sure your venv exists and edit this script if needed." -ForegroundColor Yellow
}

# Start uvicorn with the backend module
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
