# Physics-guided deep learning for joint inversion of vertical electrical sounding and magnetotelluric data

**Paul Goyes-Peñafiel · Adrián Pérez-Montejo · Umair bin Waheed · Henry Arguello**

**Article:** [DOI: 10.18273/revbol.v48n3-2026005](https://doi.org/10.18273/revbol.v48n3-2026005)  
**License:** [MIT](LICENSE)  
**Frameworks:** [TensorFlow](https://www.tensorflow.org/) and [SimPEG 0.25.2](https://simpeg.xyz/)

## Overview

This repository contains the official numerical implementation accompanying the article *Physics-guided deep learning for joint inversion of vertical electrical sounding and magnetotelluric data* in **Boletín de Geología** (2026).

The proposed framework integrates differentiable forward operators for vertical electrical sounding (VES) and magnetotelluric (MT) data into a physics-guided, unsupervised neural network. The network estimates a shared one-dimensional resistivity model directly from observed data, without labeled training models or a manually specified initial resistivity model. The optimization combines relative VES and complex MT data misfits with vertical model regularization on a predefined depth grid.

The repository includes inversion notebooks, synthetic and field observations, reference and recovered models, archived numerical results, conventional inversion baselines, and evaluation scripts. It is a numerical reproduction package: publication figures and dedicated plotting routines are intentionally excluded.

## Contents

- [Experiments](#experiments)
- [Repository structure](#repository-structure)
- [Requirements and installation](#requirements-and-installation)
- [Running the experiments](#running-the-experiments)
- [Hyperparameters](#hyperparameters)
- [Data and numerical results](#data-and-numerical-results)
- [Reproducibility notes](#reproducibility-notes)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## Experiments

| Experiment | Description | Proposed method | Conventional methods |
| --- | --- | --- | --- |
| I | Synthetic sensitivity analysis of the joint inversion weight and regularization weight; observational-noise robustness | TensorFlow | — |
| II | Synthetic comparison on a fixed 2% noisy dataset; 30 network initializations and independent noise robustness tests | TensorFlow | Joint SimPEG, pyGIMLi, IPI2Win |
| III | Joint inversion of co-located field observations from Piedecuesta, Santander, Colombia; field hyperparameter selection and comparison | TensorFlow | Joint SimPEG, pyGIMLi, IPI2Win, ZondMT1D |

The three proposed-method notebooks are intended for Google Colab. The joint SimPEG baselines run in a separate local Python environment. IPI2Win and ZondMT1D were run externally; their archived models are included for numerical cross-evaluation.

## Repository structure

```text
Jointinversion_MTVES/
├── COLAB/
│   ├── Experiment_1/
│   │   └── EXP1_PROPOSED_COLAB.ipynb
│   ├── Experiment_2/
│   │   └── EXP2_PROPOSED_COLAB.ipynb
│   ├── Experiment_3/
│   │   └── EXP3_PROPOSED_COLAB.ipynb
│   └── Baselines/
│       └── PYGIMLI_VES_EXP2_EXP3_COLAB.ipynb
├── LOCAL/
│   ├── Experiment_2/
│   │   ├── EXP2_JOINT_SIMPEG.ipynb
│   │   └── simpeg_experiment2_ORIGINAL_SPEC_FIXED_BETA/
│   └── Experiment_3/
│       ├── EXP3_JOINT_SIMPEG_LOCAL.ipynb
│       └── EXP3_JOINT_SIMPEG_LOCAL_RESULTS/
├── RESULTS/
│   ├── Experiment_1/
│   │   ├── data_models/
│   │   └── tables/
│   ├── Experiment_2/
│   │   ├── data_models/
│   │   ├── pygimli/
│   │   └── tables/
│   └── Experiment_3/
│       ├── data_models/
│       ├── proposed/
│       └── tables/
├── evaluate_exp2.py
├── evaluate_exp3.py
├── verify_exp2_input.py
├── environment_local.yml
├── requirements_local.txt
├── install_local.ps1
├── run_exp2_simpeg.ps1
├── MANIFEST_SHA256.txt
├── README_EXP2_LOCAL.md
├── README.md
└── LICENSE
```

| Directory or file | Purpose |
| --- | --- |
| `COLAB/` | Proposed TensorFlow inversions and VES-only pyGIMLi baseline notebooks. |
| `LOCAL/` | Joint SimPEG notebooks and archived baseline outputs. |
| `RESULTS/` | Observations, recovered models, predicted responses, hyperparameter sweeps, noise experiments, and numerical tables. |
| `evaluate_exp2.py`, `evaluate_exp3.py` | Common-forward numerical evaluation of archived inversion models. |
| `verify_exp2_input.py` | Integrity check of the fixed 2% noisy observations shared across methods. |
| `requirements_local.txt`, `environment_local.yml` | Dependency specifications for local SimPEG execution. |
| `install_local.ps1`, `run_exp2_simpeg.ps1` | Windows installation and execution helpers. |
| `README_EXP2_LOCAL.md` | Detailed instructions for the Experiment II joint SimPEG baseline. |
| `MANIFEST_SHA256.txt` | SHA-256 checksums of the packaged numerical files and documentation. |

## Requirements and installation

### 1. Google Colab — proposed method

The original project README documented Google Colab with **Python 3.10 and TensorFlow 2.19.0**. Colab runtimes change over time; check the actual Python and package versions in the current runtime before execution. The updated notebooks report their TensorFlow version, but do not all pin the entire Colab environment.

Required Python packages:

| Package | Purpose |
| --- | --- |
| TensorFlow / Keras | Differentiable forward operators, neural network and AdamW optimization |
| NumPy | Numerical arrays and synthetic data generation |
| SciPy | Numerical utilities, physical constants and filtering |
| pandas | Numerical tables and data processing |
| openpyxl | Excel input/output |
| pyGIMLi | VES-only conventional baseline; required by the pyGIMLi notebook and the corresponding section of Experiment II |

For a Colab runtime, install missing dependencies before running the notebooks:

```python
%pip install tensorflow==2.19.0 numpy scipy pandas openpyxl
```

For the VES-only baseline:

```python
%pip install pygimli==1.6.1 pandas openpyxl
```

Restart the runtime if required after installation. The standalone pyGIMLi notebook pins version 1.6.1; the Experiment II notebook can install pyGIMLi without a version pin if it is missing. Preinstall version 1.6.1 when a consistent baseline environment is desired. TensorFlow and pyGIMLi version compatibility should be checked if the Colab runtime differs from the original environment.

A GPU is optional; the numerical results and runtime may depend on the hardware and software environment. Google Drive can be mounted by the notebooks to save generated data and models.

### 2. Local environment — joint SimPEG

Python **3.11** and **SimPEG 0.25.2** are the target local configuration. The exact declared package constraints in [`requirements_local.txt`](requirements_local.txt) are:

```text
numpy>=1.26,<3
scipy>=1.11,<2
pandas>=2.0,<3
matplotlib>=3.8,<4
openpyxl>=3.1,<4
jupyterlab>=4,<5
ipykernel>=6,<7
simpeg==0.25.2
discretize>=0.11,<1
nbconvert>=7,<8
```

Matplotlib remains an environment dependency for compatibility with the inversion software; the repository does not include publication plotting routines.

Clone the repository:

```bash
git clone https://github.com/PAULGOYES/Jointinversion_MTVES.git
cd Jointinversion_MTVES
```

**Option A — Conda (recommended for a cross-platform environment):**

```bash
conda env create -f environment_local.yml
conda activate mtves-joint-local
python -m pip install -r requirements_local.txt
python -m jupyter lab
```

**Option B — Windows PowerShell:**

From the repository root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\install_local.ps1
.\.venv_local\Scripts\python.exe -m jupyter lab
```

The script creates the `.venv_local` virtual environment and registers its Jupyter kernel. In JupyterLab, select **Python (mtves-joint-local)** if using the registered kernel.

**Option C — Python virtual environment (Linux/macOS):**

```bash
python3.11 -m venv .venv_local
source .venv_local/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_local.txt
python -m jupyter lab
```

The requirements file specifies compatible ranges rather than an exact lockfile for all transitive dependencies.

## Running the experiments

### Experiment I — synthetic sensitivity analysis

[Open In Colab](https://colab.research.google.com/github/PAULGOYES/Jointinversion_MTVES/blob/main/COLAB/Experiment_1/EXP1_PROPOSED_COLAB.ipynb)

Open [`EXP1_PROPOSED_COLAB.ipynb`](COLAB/Experiment_1/EXP1_PROPOSED_COLAB.ipynb) and execute its cells sequentially.

The notebook defines the synthetic reference model and acquisition geometry, evaluates the full 11 × 33 alpha–lambda grid, selects hyperparameters using model log10-RMSE, and evaluates robustness over five noise realizations at each of 2%, 5% and 10%. Archived models and tables are available under [`RESULTS/Experiment_1/`](RESULTS/Experiment_1/).

### Experiment II — initialization sensitivity and conventional comparison

[Open In Colab](https://colab.research.google.com/github/PAULGOYES/Jointinversion_MTVES/blob/main/COLAB/Experiment_2/EXP2_PROPOSED_COLAB.ipynb)

Open [`EXP2_PROPOSED_COLAB.ipynb`](COLAB/Experiment_2/EXP2_PROPOSED_COLAB.ipynb) to run the proposed method. The notebook evaluates 30 network initializations under a fixed noisy dataset and separate noise robustness experiments. The representative realization is chosen by proximity to the component-wise median model in log10-resistivity space.

For the conventional joint inversion, open [`EXP2_JOINT_SIMPEG.ipynb`](LOCAL/Experiment_2/EXP2_JOINT_SIMPEG.ipynb) in the local environment. Before running it, verify the shared observations from the repository root:

```bash
python verify_exp2_input.py
```

The required file is [`EXP2_SHARED_NOISY_DATA.npz`](RESULTS/Experiment_2/data_models/EXP2_SHARED_NOISY_DATA.npz). Use the keys `fixed_2pct_30seed_ves` and `fixed_2pct_30seed_mt` for the principal comparison, not the five independent 2% noise realizations. The archived fixed noise seed is `4048398424`.

To execute the local SimPEG notebook automatically on Windows, after creating the local environment:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\run_exp2_simpeg.ps1
```

See [`README_EXP2_LOCAL.md`](README_EXP2_LOCAL.md) for additional details. The archived fixed-beta results are under [`LOCAL/Experiment_2/simpeg_experiment2_ORIGINAL_SPEC_FIXED_BETA/`](LOCAL/Experiment_2/simpeg_experiment2_ORIGINAL_SPEC_FIXED_BETA/).

### Experiment III — field application

[Open In Colab](https://colab.research.google.com/github/PAULGOYES/Jointinversion_MTVES/blob/main/COLAB/Experiment_3/EXP3_PROPOSED_COLAB.ipynb)

Open [`EXP3_PROPOSED_COLAB.ipynb`](COLAB/Experiment_3/EXP3_PROPOSED_COLAB.ipynb) and run the cells sequentially. The notebook contains the field observations and performs an independent 363-configuration hyperparameter sweep. Hyperparameters are selected using the equal-weight field data discrepancy, without a known reference resistivity model.

Run [`EXP3_JOINT_SIMPEG_LOCAL.ipynb`](LOCAL/Experiment_3/EXP3_JOINT_SIMPEG_LOCAL.ipynb) in the local environment for the conventional joint inversion. The archived proposed and baseline outputs are located in [`RESULTS/Experiment_3/`](RESULTS/Experiment_3/) and [`LOCAL/Experiment_3/EXP3_JOINT_SIMPEG_LOCAL_RESULTS/`](LOCAL/Experiment_3/EXP3_JOINT_SIMPEG_LOCAL_RESULTS/).

The field dataset consists of 21 VES observations and 31 complex MT impedance observations from Piedecuesta, Santander, Colombia (SIGAC repository, 2025). Repeated VES electrode spacings are retained. The finite model grid extending to approximately 10.51 km is a numerical parameterization, not a formal depth of investigation.

### VES-only conventional baselines — Experiments II and III

[Open In Colab](https://colab.research.google.com/github/PAULGOYES/Jointinversion_MTVES/blob/main/COLAB/Baselines/PYGIMLI_VES_EXP2_EXP3_COLAB.ipynb)

Open [`PYGIMLI_VES_EXP2_EXP3_COLAB.ipynb`](COLAB/Baselines/PYGIMLI_VES_EXP2_EXP3_COLAB.ipynb) to execute the pyGIMLi inversions. The notebook includes the archived VES observations for the two comparisons.

IPI2Win and ZondMT1D are external software packages. Their recovered models are supplied for common-forward evaluation; the repository does not automate their original manual inversion sessions.

### Numerical evaluation without rerunning the inversions

From the repository root, activate the local environment and execute:

```bash
python verify_exp2_input.py
python evaluate_exp2.py
python evaluate_exp3.py
```

These scripts evaluate the archived models and regenerate numerical comparison files, without training the neural network or generating figures. Run them on a working copy if the original archived outputs must remain unchanged, as the scripts write to the results directories.

## Hyperparameters

The selected proposed-method configurations reported in the article are:

| Parameter | Experiment I | Experiment II | Experiment III |
| --- | ---: | ---: | ---: |
| Joint weight (alpha) | **0.8** | **0.8** | **0.3** |
| Model regularization weight (lambda) | **3.162 × 10⁻³** | **3.162 × 10⁻³** | **3.162 × 10⁻⁸** |
| Learning rate | 10⁻⁴ | 10⁻⁴ | 10⁻⁴ |
| Optimizer | AdamW | AdamW | AdamW |
| Additional weight decay | 0 | 0 | 0 |
| Maximum epochs | 500 | 500 | 500 |
| Neurons per hidden layer | 256 | 256 | 256 |
| Residual fully connected blocks | 2 | 2 | 2 |
| Data-only warm-up epochs | 50 | 50 | 50 |
| Regularization ramp epochs | 50 | 50 | 50 |
| Resistivity bounds (ohm m) | 1–1,000 | 1–1,000 | 1–100,000 |
| Full model resistivity parameters | 25 | 25 | 27 |
| VES submodel resistivity parameters | 16 | 16 | 9 |
| VES observations | 25 | 25 | 21 |
| MT complex observations | 31 | 31 | 31 |

Experiments I and III evaluate 11 alpha values (0 to 1, step 0.1) and 33 logarithmically spaced lambda values (10⁻⁸ to 10⁰). Experiment II retains the synthetic hyperparameters selected in Experiment I. Noise robustness runs in Experiments I and II use the discrepancy-based stopping rule described in the article, subject to a maximum of 500 epochs.

The neural-network regularization weight lambda is distinct from the SimPEG trade-off parameter beta. SimPEG regularization is calibrated independently.

## Data and numerical results

The archived numerical outputs are the reference for inspecting the paper's reported results. CSV files contain tabular metrics; NPZ files store NumPy arrays, including observations, models and responses; XLSX files contain structured numerical summaries and results.

### Main files corresponding to the paper's tables

| Paper table | Numerical file |
| --- | --- |
| Table 1 — Experiment I alpha sensitivity | [`Table_EXP1_alpha_selection.csv`](RESULTS/Experiment_1/tables/Table_EXP1_alpha_selection.csv) |
| Table 2 — Experiment I noise robustness | [`Table_EXP1_noise_robustness.csv`](RESULTS/Experiment_1/tables/Table_EXP1_noise_robustness.csv) |
| Table 3 — Experiment II method comparison | [`Table_EXP2_methods_common_forward_VERIFIED.csv`](RESULTS/Experiment_2/tables/Table_EXP2_methods_common_forward_VERIFIED.csv) |
| Table 4 — Experiment II initialization statistics | [`Step2_2pct_30runs_summary.csv`](RESULTS/Experiment_2/tables/Step2_2pct_30runs_summary.csv) |
| Table 5 — Experiment II noise robustness | [`Table_EXP2_noise_2_5_10_PAPER.csv`](RESULTS/Experiment_2/tables/Table_EXP2_noise_2_5_10_PAPER.csv) |
| Table 6 — Experiment III alpha sensitivity | [`Table_EXP3_alpha_selection.csv`](RESULTS/Experiment_3/tables/Table_EXP3_alpha_selection.csv) |
| Table 7 — Experiment III method comparison | [`Table_EXP3_methods_common_forward.csv`](RESULTS/Experiment_3/tables/Table_EXP3_methods_common_forward.csv) |

### Selected data and model archives

| Experiment | File | Content |
| --- | --- | --- |
| I | [`experiment1_DEFINITIVE_FINAL_models.npz`](RESULTS/Experiment_1/data_models/experiment1_DEFINITIVE_FINAL_models.npz) | Synthetic models and archived inversion results |
| I | [`Table_EXP1_alpha_lambda_full_grid.csv`](RESULTS/Experiment_1/tables/Table_EXP1_alpha_lambda_full_grid.csv) | Complete hyperparameter sweep |
| II | [`EXP2_SHARED_NOISY_DATA.npz`](RESULTS/Experiment_2/data_models/EXP2_SHARED_NOISY_DATA.npz) | Shared observations, acquisition geometry and noise realizations |
| II | [`experiment2_DEFINITIVE_results.npz`](RESULTS/Experiment_2/data_models/experiment2_DEFINITIVE_results.npz) | Proposed-method numerical results |
| II | [`EXP2_common_forward.npz`](RESULTS/Experiment_2/data_models/EXP2_common_forward.npz) | Common-forward arrays and archived baseline information |
| III | [`experiment3_DEFINITIVO_CORREGIDO_results.npz`](RESULTS/Experiment_3/proposed/experiment3_DEFINITIVO_CORREGIDO_results.npz) | Proposed field inversion results |
| III | [`Table_EXP3_alpha_lambda_field_grid_complete.csv`](RESULTS/Experiment_3/proposed/Table_EXP3_alpha_lambda_field_grid_complete.csv) | Complete field hyperparameter sweep |
| III | [`field_classical_baselines.npz`](RESULTS/Experiment_3/data_models/field_classical_baselines.npz) | Conventional field models and cross-evaluation data |

Example of reading an archived NPZ file from the repository root:

```python
import numpy as np

with np.load("RESULTS/Experiment_2/data_models/EXP2_SHARED_NOISY_DATA.npz") as data:
    print(data.files)
    ves = data["fixed_2pct_30seed_ves"]
    mt = data["fixed_2pct_30seed_mt"]
```

## Reproducibility notes

- The archived observations and model outputs are retained to facilitate numerical comparisons. Some notebook runs generate new random seeds or noise realizations, so fresh training runs are not guaranteed to reproduce the archived metrics bit for bit. For the main Experiment II comparison, use the same archived 2% observations across all methods.
- Notebooks may mount Google Drive and clear their configured output directory when `CLEAN_START` or `CLEAN_CACHE` is enabled. Review those settings and use a new output directory before execution to avoid overwriting prior results.
- The principal Experiment II table uses the archived fixed-beta SimPEG results. Independently recomputed pyGIMLi metrics differ slightly from the archived paper row; both are retained separately rather than replacing the paper values.
- Experiment III historical SimPEG summaries may contain an older informational neural lambda reference. The current notebook uses the corrected reference (3.162 × 10⁻⁸); it is not used as SimPEG beta.
- The retained numerical files do not include the original ZondMT1D runtime record; missing values are not inferred. External IPI2Win and ZondMT1D sessions cannot be reproduced automatically from this repository alone.
- The Experiment I selection code retains its original small-lambda grouping tolerance. For independent reaggregation of the sweep, group by distinct stored lambda values (or use an explicitly small relative tolerance with zero absolute tolerance). The selected lambda is unchanged by that correction.
- The numerical packaging process did not rerun the complete inversion experiments. Runtime measurements are implementation-specific and should not be interpreted as hardware-normalized benchmarks.
- `MANIFEST_SHA256.txt` documents the packaged file checksums. Line-ending conversion or later edits may alter text-file checksums. Use `python verify_exp2_input.py` for the independent shared-observation fingerprint check.

## Citation

If you use this code, data or methodology in your research, please cite the accompanying article:

Goyes-Peñafiel, P., Pérez-Montejo, A., bin Waheed, U., & Arguello, H. (2026). Physics-guided deep learning for joint inversion of vertical electrical sounding and magnetotelluric data. *Boletín de Geología, 48*(3), 91–108. https://doi.org/10.18273/revbol.v48n3-2026005

```bibtex
@article{GoyesPenafiel2026MTVES,
  author  = {Goyes-Peñafiel, Paul and Pérez-Montejo, Adrián and bin Waheed, Umair and Arguello, Henry},
  title   = {Physics-guided deep learning for joint inversion of vertical electrical sounding and magnetotelluric data},
  journal = {Boletín de Geología},
  year    = {2026},
  volume  = {48},
  number  = {3},
  pages   = {91--108},
  doi     = {10.18273/revbol.v48n3-2026005}
}
```

## Acknowledgements

This research was funded by the Vicerrectoría de Investigación y Extensión, Universidad Industrial de Santander, under Project 4619.

## License

The repository software is distributed under the [MIT License](LICENSE). Third-party software and datasets remain subject to their respective licenses and terms of use.

## Contact

For questions about the methodology, implementation, or numerical reproduction, please contact:

- **Paul Goyes-Peñafiel** — [goyes.yesid@gmail.com](mailto:goyes.yesid@gmail.com)
- **Adrián Pérez-Montejo** — [aapm132630@gmail.com](mailto:aapm132630@gmail.com)

Universidad Industrial de Santander (UIS), Bucaramanga, Colombia.

You may also use the [GitHub Issues](https://github.com/PAULGOYES/Jointinversion_MTVES/issues) page to report reproducibility or implementation issues.
