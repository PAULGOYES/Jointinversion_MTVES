"""Common-forward evaluation inputs for Experiment II (fixed-beta SimPEG).
Extracted from the definitive comparison script; no plots or inversion.
"""
from pathlib import Path
import numpy as np
import pandas as pd
def find_repo_root() -> Path:
    candidates = []
    try:
        here = Path(__file__).resolve().parent
        candidates.extend([here, *here.parents])
    except NameError:
        pass
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if (c / "RESULTS").exists() and (c / "LOCAL").exists():
            return c
    raise FileNotFoundError("No se encontró la raíz de MTVES_repo.")


def require(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Falta {label}: {path}")
    return path


VES_WEIGHTS = np.asarray(
    [105, 0, -262, 0, 416, 0, -746, 0, 1605, 0, -4390, 0,
     13396, 0, -27841, 0, 16448, 0, 8183, 0, 2525, 0, 336, 0, 225],
    dtype=float,
)


_FILTER_INDEX = np.arange(25, dtype=float)


_VES_SCALE = np.exp((-10.0 + 0.5 * _FILTER_INDEX) * np.log(10.0) / 4.438)


MU0 = 4.0e-7 * np.pi


def forward_ves_numpy(ab2, resistivities, thicknesses):
    ab2 = np.asarray(ab2, dtype=float)
    rho = np.asarray(resistivities, dtype=float)
    thk = np.asarray(thicknesses, dtype=float)
    up = _VES_SCALE[:, None] * ab2[None, :]
    ti = np.ones_like(up) * rho[-1]
    for lay in range(thk.size - 1, -1, -1):
        tan_h = np.tanh(thk[lay] / up)
        r = rho[lay]
        ti = (ti + r * tan_h) / (1.0 + ti * tan_h / r)
    return np.tensordot(VES_WEIGHTS, ti, axes=([0], [0])) / 1e4


def forward_mt_numpy(frequencies, resistivities, thicknesses):
    f = np.asarray(frequencies, dtype=float)
    rho = np.asarray(resistivities, dtype=float)
    thk = np.asarray(thicknesses, dtype=float)
    w = 2.0 * np.pi * f
    z = np.sqrt(1j * w * MU0 * rho[-1]).astype(np.complex128)
    for j in range(thk.size - 1, -1, -1):
        r = complex(rho[j])
        h = complex(thk[j])
        dj = np.sqrt(1j * w * MU0 / r)
        wj = dj * r
        ej = np.exp(-2.0 * h * dj)
        rj = (wj - z) / (wj + z)
        re = rj * ej
        z = wj * ((1.0 - re) / (1.0 + re))
    return np.asarray(z, dtype=np.complex128)


ROOT = find_repo_root()


RESULTS = ROOT / "RESULTS"





exp2_npz = require(
    RESULTS / "Experiment_2" / "data_models" / "experiment2_DEFINITIVE_results.npz",
    "resultado Proposed de EXP2",
)


pyg_npz = require(
    RESULTS / "Experiment_2" / "pygimli" / "PyGIMLi_models.npz",
    "resultado PyGIMLi de EXP2",
)


sim_dir = ROOT / "LOCAL" / "Experiment_2" / "simpeg_experiment2_ORIGINAL_SPEC_FIXED_BETA"


sim_model_csv = require(sim_dir / "SimPEG_2pct_same_realization_model.csv", "modelo SimPEG fixed-beta")


sim_ves_csv = require(sim_dir / "SimPEG_2pct_same_realization_VES.csv", "VES SimPEG fixed-beta")


sim_mt_csv = require(sim_dir / "SimPEG_2pct_same_realization_MT.csv", "MT SimPEG fixed-beta")


require(sim_dir / "SimPEG_2pct_baseline_configuration.csv", "configuración SimPEG fixed-beta")


EXP2 = np.load(exp2_npz, allow_pickle=False)


EXP2_FREQ = EXP2["frequencies"].astype(float)


EXP2_AB2 = EXP2["ab2"].astype(float)


EXP2_TRUE_GRID = EXP2["true_model_grid"].astype(float)


EXP2_VES_OBS = EXP2["noisy_2pct_ves"].astype(float)


EXP2_MT_OBS = EXP2["noisy_2pct_mt"].astype(np.complex128)


EXP2_PROP_VES = EXP2["representative_ves_pred"].astype(float)


EXP2_PROP_MT = EXP2["representative_mt_pred"].astype(np.complex128)


EXP2_THK = EXP2["inversion_thicknesses"].astype(float)


EXP2_MEAN = EXP2["mean_model_30_runs"].astype(float)


EXP2_STD_RHO = EXP2["std_model_30_runs"].astype(float)


EXP2_LOW = EXP2["proposed_model_low_1sigma_30seeds"].astype(float)


EXP2_HIGH = EXP2["proposed_model_high_1sigma_30seeds"].astype(float)


PYG2 = np.load(pyg_npz, allow_pickle=False)


if "inverted_resistivities" in PYG2.files:
    PYG2_MODEL = PYG2["inverted_resistivities"].astype(float)
    PYG2_VES = PYG2["predicted_ves"].astype(float)
    PYG2_THK = PYG2["inversion_thicknesses"].astype(float)
else:
    PYG2_MODEL = PYG2["main_2pct_model"].astype(float)
    PYG2_VES = PYG2["main_2pct_response"].astype(float)
    PYG2_THK = np.logspace(0.0, 0.9, 15).astype(float)


PYG2_VES_NATIVE = PYG2_VES.copy()
PYG2_VES = forward_ves_numpy(EXP2_AB2, PYG2_MODEL, PYG2_THK)
PYG2_MT = forward_mt_numpy(EXP2_FREQ, PYG2_MODEL, PYG2_THK)


IPI2_RHO = np.array([14.74, 170.0, 32.25], dtype=float)


IPI2_THK = np.array([3.919, 49.79], dtype=float)


IPI2_VES = forward_ves_numpy(EXP2_AB2, IPI2_RHO, IPI2_THK)


IPI2_MT = forward_mt_numpy(EXP2_FREQ, IPI2_RHO, IPI2_THK)


sim_model = np.genfromtxt(sim_model_csv, delimiter=",", names=True)


sim_ves = np.genfromtxt(sim_ves_csv, delimiter=",", names=True)


sim_mt = np.genfromtxt(sim_mt_csv, delimiter=",", names=True)


EXP2_SIMPEG_MODEL = np.asarray(sim_model["resistivity_Ohm_m"], dtype=float)


EXP2_SIMPEG_VES = np.asarray(sim_ves["VES_predicted_SimPEG_Ohm_m"], dtype=float)


EXP2_SIMPEG_MT = (
    np.asarray(sim_mt["MT_predicted_real"], dtype=float)
    + 1j * np.asarray(sim_mt["MT_predicted_imag"], dtype=float)
)


if not np.allclose(sim_ves["AB2_m"], EXP2_AB2, rtol=0, atol=1e-8):
    raise RuntimeError("EXP2: AB/2 Proposed-SimPEG no coincide.")


if not np.allclose(sim_mt["frequency_Hz"], EXP2_FREQ, rtol=1e-6, atol=1e-6):
    raise RuntimeError("EXP2: frecuencias Proposed-SimPEG no coinciden.")


if not np.allclose(sim_ves["VES_observed_2pct_Ohm_m"], EXP2_VES_OBS, rtol=1e-6, atol=1e-6):
    raise RuntimeError("EXP2: los datos VES 2% no son los mismos.")


if not np.allclose(sim_mt["MT_observed_real"] + 1j*sim_mt["MT_observed_imag"], EXP2_MT_OBS, rtol=1e-6, atol=1e-7):
    raise RuntimeError("EXP2: los datos MT 2% no son los mismos.")


# Store the numeric cross-evaluation arrays, including the manual IPI2Win model.
np.savez(RESULTS/'Experiment_2'/'data_models'/'EXP2_common_forward.npz',
    ab2=EXP2_AB2, frequencies=EXP2_FREQ, observed_ves=EXP2_VES_OBS, observed_mt=EXP2_MT_OBS,
    proposed_ves=EXP2_PROP_VES, proposed_mt=EXP2_PROP_MT,
    simpeg_resistivity=EXP2_SIMPEG_MODEL, simpeg_ves=EXP2_SIMPEG_VES, simpeg_mt=EXP2_SIMPEG_MT,
    pygimli_resistivity=PYG2_MODEL, pygimli_thicknesses=PYG2_THK, pygimli_ves=PYG2_VES, pygimli_ves_native=PYG2_VES_NATIVE, pygimli_mt=PYG2_MT,
    ipi2win_resistivity=IPI2_RHO, ipi2win_thicknesses=IPI2_THK, ipi2win_ves=IPI2_VES, ipi2win_mt=IPI2_MT)
# Recompute the data-domain metrics; reconstruction errors and timings are retained separately.
alpha=float(EXP2['alpha_star']) if 'alpha_star' in EXP2.files else 0.8
rows=[]
for method,v,z in [('Proposed',EXP2_PROP_VES,EXP2_PROP_MT),('Joint SimPEG L2',EXP2_SIMPEG_VES,EXP2_SIMPEG_MT),('PyGIMLi',PYG2_VES,PYG2_MT),('IPI2Win',IPI2_VES,IPI2_MT)]:
    ev=(v-EXP2_VES_OBS)/np.abs(EXP2_VES_OBS)
    ez=(z-EXP2_MT_OBS)/np.abs(EXP2_MT_OBS)
    pv=np.mean(ev**2); pm=np.mean(np.abs(ez)**2)
    mag=(np.abs(z)-np.abs(EXP2_MT_OBS))/np.abs(EXP2_MT_OBS)
    phase=np.degrees(np.angle(np.exp(1j*(np.angle(z)-np.angle(EXP2_MT_OBS)))))
    rows.append({'Method':method,'VES_RMSPE_pct':100*np.sqrt(pv),'MT_complex_RMSPE_pct':100*np.sqrt(pm),'absZ_RMSPE_pct':100*np.sqrt(np.mean(mag**2)),'MT_phase_RMSE_deg':np.sqrt(np.mean(phase**2)),'Weighted_joint_NRMS_pct':100*np.sqrt(alpha*pv+(1-alpha)*pm)})
pd.DataFrame(rows).to_csv(RESULTS/'Experiment_2'/'tables'/'EXP2_common_forward_recomputed.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
