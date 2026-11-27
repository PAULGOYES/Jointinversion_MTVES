$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ROOT

$PYTHON = Join-Path $ROOT ".venv_local\Scripts\python.exe"
if (-not (Test-Path $PYTHON)) {
    Write-Host "No se encontró .venv_local. Ejecuta primero:" -ForegroundColor Yellow
    Write-Host "  Set-ExecutionPolicy -Scope Process Bypass -Force"
    Write-Host "  .\install_local.ps1"
    exit 1
}

& $PYTHON .\verify_exp2_input.py
& $PYTHON -c "import simpeg, numpy, scipy, pandas, matplotlib, openpyxl; print('SimPEG', simpeg.__version__)"

$NB = "LOCAL\Experiment_2\EXP2_JOINT_SIMPEG.ipynb"
$OUT = "EXP2_JOINT_SIMPEG_EXECUTED.ipynb"

Write-Host "Ejecutando Joint SimPEG Experiment II con la misma realización 2%..." -ForegroundColor Cyan
& $PYTHON -m jupyter nbconvert --to notebook --execute $NB --output $OUT --output-dir "LOCAL\Experiment_2" --ExecutePreprocessor.timeout=-1

Write-Host "Listo." -ForegroundColor Green
Write-Host "Resultados: simpeg_experiment2_ORIGINAL_SPEC_FIXED_BETA"
Write-Host "Notebook ejecutado: LOCAL\Experiment_2\$OUT"
