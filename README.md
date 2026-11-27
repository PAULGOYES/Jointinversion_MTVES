# MT–VES Joint Inversion — numerical reproduction package

Physics-guided deep learning for joint inversion of vertical electrical sounding and magnetotelluric data. This archive retains the inversion notebooks, input observations, numerical results, and environment files. Publication figures, plotting code, notebook cell outputs, and obsolete graphics exports are excluded.

## Experiment notebooks

| Experiment | Proposed (Google Colab) | Conventional baseline |
|---|---|---|
| I | `COLAB/Experiment_1/EXP1_PROPOSED_COLAB.ipynb` | — |
| II | `COLAB/Experiment_2/EXP2_PROPOSED_COLAB.ipynb` | `LOCAL/Experiment_2/EXP2_JOINT_SIMPEG.ipynb` |
| III | `COLAB/Experiment_3/EXP3_PROPOSED_COLAB.ipynb` | `LOCAL/Experiment_3/EXP3_JOINT_SIMPEG_LOCAL.ipynb` |

The PyGIMLi VES-only baselines are in `COLAB/Baselines/PYGIMLI_VES_EXP2_EXP3_COLAB.ipynb`. Run notebook cells in order. The retained configurations are alpha=0.8, lambda≈3.1623e-3 for Experiments I and II, and alpha=0.3, lambda≈3.1623e-8 for Experiment III. Neural lambda is not SimPEG beta. The results directories contain the archived numerical realizations, models, responses, sweeps and metrics. Fresh stochastic runs can differ from the archived results.

## Local execution

Install the environment using `requirements_local.txt` and `install_local.ps1` (Windows), or `conda env create -f environment_local.yml` and `conda activate mtves-joint-local`. Open JupyterLab in the repository root. See `README_EXP2_LOCAL.md` for the fixed 2% shared realization and automated SimPEG launcher. The exact shared observations are included at `RESULTS/Experiment_2/data_models/EXP2_SHARED_NOISY_DATA.npz`.

## Numerical evaluation (no plotting)

From the repository root, with NumPy, pandas and openpyxl installed:

```sh
python verify_exp2_input.py
python evaluate_exp2.py
python evaluate_exp3.py
```

These scripts verify the shared data and recompute numerical comparisons from archived models/responses. `evaluate_exp2.py` retains the common-forward arrays, the transcribed IPI2Win model and both native and common-forward PyGIMLi VES responses in `RESULTS/Experiment_2/data_models/EXP2_common_forward.npz`. `evaluate_exp3.py` preserves the field classical models and cross-evaluations in `RESULTS/Experiment_3/data_models/field_classical_baselines.npz` and regenerates the field selection and comparison tables. IPI2Win and ZondMT1D are external manual inversions; their retained models permit forward cross-evaluation, not automatic replication of the external inversion sessions.

## Traceability and limitations

- The Experiment II comparison table uses the retained fixed-beta SimPEG metrics; the obsolete SimPEG row and the incorrect 1% label for the 2% noise summary were corrected from the supplied numerical files. The independent recomputed table is retained separately: small differences exist between the archived pyGIMLi paper metrics and the common-forward metrics recalculated from the saved model. The original pyGIMLi paper row has not been overwritten.
- The Experiment III SimPEG notebook's informational neural lambda reference was corrected from 3.1623e-7 to 3.1623e-8. Historical saved SimPEG summaries/workbook may still contain the old informational reference; this value is not used as SimPEG beta.
- ZondMT1D runtime is missing from the archived numerical results. It is retained as missing rather than inferred.
- The complete finite grid (~10.51 km in Experiment III) is a numerical extent, not a formal depth of investigation.
- The original inversion notebooks were not rerun during packaging. Syntax and references to removed variables were checked; the numerical evaluation scripts and shared-data verification were executed. The pre-existing Experiment I lambda grouping tolerance was not changed, to preserve inversion and selection code as supplied.
