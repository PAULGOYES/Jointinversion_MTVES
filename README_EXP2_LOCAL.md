# Experiment II — Joint SimPEG local (paquete limpio)

Este paquete contiene **solo lo necesario** para rerunear el baseline Joint SimPEG de Experiment II con la misma realización observacional al 2% usada por las 30 inicializaciones del método propuesto.

## Dato compartido correcto

El archivo requerido **sí está incluido**:

`RESULTS/Experiment_2/data_models/EXP2_SHARED_NOISY_DATA.npz`

Para la comparación principal deben usarse estas claves:

- `fixed_2pct_30seed_ves`
- `fixed_2pct_30seed_mt`
- `fixed_2pct_30seed_noise_seed`

Las claves `noise_2pct_ves`, `noise_2pct_mt` y `noise_2pct_seeds` contienen **cinco realizaciones distintas** destinadas al análisis de robustez al ruido y no deben usarse para la comparación principal Proposed vs Joint SimPEG.

Seed del dataset fijo 2%: `4048398424`  
SHA256 VES+MT del dataset fijo 2%: `5d5234603c7281b773a567c3684422f9aed31454e64dfc259ae59a2821685d03`

## Requisitos

- Windows + PowerShell
- Python 3.11
- SimPEG 0.25.2
- NumPy, SciPy, pandas, matplotlib, openpyxl, JupyterLab, ipykernel, nbconvert y discretize

Los paquetes están fijados en `requirements_local.txt`.

## Instalación desde cero

Desde la carpeta `MTVES_repo`:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\install_local.ps1
```

Esto crea `.venv_local` localmente. El entorno virtual **no se incluye en el ZIP** porque ocupa cientos de MB y se puede regenerar con los archivos de requisitos.

## Verificar el NPZ antes de invertir

```powershell
.\.venv_local\Scripts\python.exe .\verify_exp2_input.py
```

Debe imprimir `NPZ OK`, alpha 0.8, lambda ~3.162e-3 y el fingerprint indicado arriba.

## Ejecutar automáticamente

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\run_exp2_simpeg.ps1
```

O abrir Jupyter manualmente:

```powershell
.\.venv_local\Scripts\python.exe -m jupyter lab
```

y ejecutar:

`LOCAL/Experiment_2/EXP2_JOINT_SIMPEG.ipynb`

## Salidas importantes

El notebook crea `simpeg_experiment2_ORIGINAL_SPEC_FIXED_BETA/`. Para actualizar el manuscrito interesan especialmente:

- `SimPEG_2pct_same_realization_metrics.csv`
- `SimPEG_2pct_same_realization_model.csv`
- `SimPEG_2pct_same_realization_VES.csv`
- `SimPEG_2pct_same_realization_MT.csv`

