$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ROOT

Write-Host "Creating local Python environment for SimPEG notebooks..." -ForegroundColor Cyan

$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    py -3.11 -m venv .venv_local
} else {
    python -m venv .venv_local
}

$PYTHON = Join-Path $ROOT ".venv_local\Scripts\python.exe"
& $PYTHON -m pip install --upgrade pip
& $PYTHON -m pip install -r (Join-Path $ROOT "requirements_local.txt")
& $PYTHON -m ipykernel install --user --name mtves-joint-local --display-name "Python (mtves-joint-local)"

Write-Host "Environment ready." -ForegroundColor Green
Write-Host "Open Jupyter with:" -ForegroundColor Cyan
Write-Host "  .\.venv_local\Scripts\python.exe -m jupyter lab"
