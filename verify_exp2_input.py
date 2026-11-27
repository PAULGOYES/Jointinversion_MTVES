from pathlib import Path
import hashlib
import numpy as np

p = Path(__file__).resolve().parent / "RESULTS" / "Experiment_2" / "data_models" / "EXP2_SHARED_NOISY_DATA.npz"
if not p.exists():
    raise FileNotFoundError(p)

d = np.load(p, allow_pickle=False)
required = [
    "ab2", "frequencies", "clean_ves", "clean_mt",
    "true_resistivity", "true_thicknesses",
    "true_model_on_inversion_grid", "ves_inversion_thicknesses",
    "mt_inversion_thicknesses", "alpha_star", "lambda_star",
    "fixed_2pct_30seed_ves", "fixed_2pct_30seed_mt",
    "fixed_2pct_30seed_noise_seed",
    "noise_2pct_ves", "noise_2pct_mt", "noise_2pct_seeds",
    "noise_5pct_ves", "noise_5pct_mt", "noise_5pct_seeds",
    "noise_10pct_ves", "noise_10pct_mt", "noise_10pct_seeds",
]
missing = [k for k in required if k not in d.files]
if missing:
    raise RuntimeError(f"Missing NPZ keys: {missing}")
assert d["fixed_2pct_30seed_ves"].shape == (25,)
assert d["fixed_2pct_30seed_mt"].shape == (31,)
assert d["noise_2pct_ves"].shape == (5, 25)
assert d["noise_2pct_mt"].shape == (5, 31)
assert d["noise_5pct_ves"].shape == (5, 25)
assert d["noise_10pct_ves"].shape == (5, 25)
fp = hashlib.sha256()
fp.update(np.ascontiguousarray(d["fixed_2pct_30seed_ves"]).tobytes())
fp.update(np.ascontiguousarray(d["fixed_2pct_30seed_mt"]).tobytes())
print("NPZ OK")
print("alpha =", float(d["alpha_star"]))
print("lambda =", float(d["lambda_star"]))
print("fixed 2% noise seed =", int(d["fixed_2pct_30seed_noise_seed"]))
print("fixed 2% SHA256 =", fp.hexdigest())
