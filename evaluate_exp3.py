"""Recompute field hyperparameter and common-forward tables from retained numerical results.
Extracted from the definitive Experiment III figure script; no graphics or inversion.
"""
from pathlib import Path
import numpy as np
import pandas as pd
def find_repo_root() -> Path:
    candidates=[]
    try:
        here=Path(__file__).resolve().parent
        candidates += [here,*here.parents]
    except NameError:
        pass
    cwd=Path.cwd().resolve()
    candidates += [cwd,*cwd.parents]
    seen=set()
    for c in candidates:
        if c in seen: continue
        seen.add(c)
        if (c/'RESULTS'/'Experiment_3').exists() and (c/'LOCAL'/'Experiment_3').exists():
            return c
    raise FileNotFoundError('Could not locate MTVES_repo.')

ROOT=find_repo_root()
PROP_DIR=ROOT/'RESULTS'/'Experiment_3'/'proposed'
PROP_NPZ=PROP_DIR/'experiment3_DEFINITIVO_CORREGIDO_results.npz'
GRID_CSV=PROP_DIR/'Table_EXP3_alpha_lambda_field_grid_complete.csv'
SIMPEG_XLSX=ROOT/'LOCAL'/'Experiment_3'/'EXP3_JOINT_SIMPEG_LOCAL_RESULTS'/'EXP3_JOINT_SIMPEG_LOCAL_results.xlsx'
OUT=ROOT/'RESULTS'/'Experiment_3'/'tables'
OUT.mkdir(parents=True,exist_ok=True)
for f in [PROP_NPZ,GRID_CSV,SIMPEG_XLSX]:
    if not f.exists(): raise FileNotFoundError(f'Missing required input: {f}')
p=np.load(PROP_NPZ,allow_pickle=False)
AB2=p['ab2'].astype(float)
FREQ=p['frequencies'].astype(float)
OBS_VES=p['observed_ves'].astype(float)
OBS_MT=p['observed_mt'].astype(np.complex128)
PROP_RHO=p['recovered_resistivity'].astype(float)
PROP_THK=p['full_inversion_thicknesses'].astype(float)
VES_THK=p['ves_inversion_thicknesses'].astype(float)
PROP_VES=p['predicted_ves'].astype(float)
PROP_MT=p['predicted_mt'].astype(np.complex128)
PROP_RUNTIME=float(p['runtime_seconds'])
ALPHA_STAR=float(p['alpha_star'])
LAMBDA_STAR=float(p['lambda_star'])

# Strict guards: prevent accidental use of the old alpha=0.8 field solution.
if not np.isclose(ALPHA_STAR,0.3,rtol=0,atol=1e-7):
    raise RuntimeError(f'Proposed result is not definitive: alpha={ALPHA_STAR}, expected 0.3.')
if not np.isclose(LAMBDA_STAR,3.16227755e-8,rtol=3e-5,atol=0):
    raise RuntimeError(f'Proposed result is not definitive: lambda={LAMBDA_STAR:.12e}.')

sim_cfg=pd.read_excel(SIMPEG_XLSX,sheet_name='configuration')
sim_metrics=pd.read_excel(SIMPEG_XLSX,sheet_name='metrics')
sim_model=pd.read_excel(SIMPEG_XLSX,sheet_name='model')
sim_ves=pd.read_excel(SIMPEG_XLSX,sheet_name='VES')
sim_mt=pd.read_excel(SIMPEG_XLSX,sheet_name='MT')
SIM_ALPHA=float(sim_cfg.loc[0,'alpha_field'])
if not np.isclose(SIM_ALPHA,ALPHA_STAR,rtol=0,atol=5e-7):
    raise RuntimeError(f'Joint SimPEG alpha={SIM_ALPHA} does not match Proposed alpha={ALPHA_STAR}.')
SIM_RHO=sim_model['resistivity_Ohm_m'].to_numpy(float)
SIM_TOP=sim_model['top_depth_m'].to_numpy(float)
SIM_THK=np.diff(SIM_TOP)
SIM_BOTTOM=sim_model['bottom_depth_plot_m'].to_numpy(float)
SIM_VES=sim_ves['predicted_apparent_resistivity_Ohm_m'].to_numpy(float)
SIM_MT=sim_mt['predicted_Z_real_Ohm'].to_numpy(float)+1j*sim_mt['predicted_Z_imag_Ohm'].to_numpy(float)
SIM_RUNTIME=float(sim_metrics.loc[0,'seconds'])
FINITE_DEPTH=float(sim_cfg.loc[0,'finite_grid_depth_m'])
INTERPRETATION_DEPTH=float(sim_cfg.loc[0,'conservative_interpretation_depth_m'])
PLOT_BOTTOM=float(SIM_BOTTOM[-1])

if not np.allclose(sim_ves['AB2_m'].to_numpy(float),AB2,rtol=0,atol=1e-8):
    raise RuntimeError('Proposed and Joint SimPEG AB/2 vectors differ.')
if not np.allclose(sim_mt['frequency_Hz'].to_numpy(float),FREQ,rtol=1e-6,atol=1e-6):
    raise RuntimeError('Proposed and Joint SimPEG frequency vectors differ.')

# -----------------------------------------------------------------------------
# Field alpha-lambda selection, recomputed from the complete 11 x 33 sweep
# -----------------------------------------------------------------------------

grid=pd.read_csv(GRID_CSV)
needed={'alpha','lambda','phi_VES','phi_MT','VES_RMSPE_pct','MT_complex_RMSPE_pct','MT_magnitude_RMSPE_pct'}
missing=needed-set(grid.columns)
if missing: raise RuntimeError(f'Missing sweep columns: {sorted(missing)}')
# Recompute the alpha-independent field-data discrepancy rather than trusting a saved column.
grid=grid.copy()
grid['field_joint_data_NRMS_pct']=100.0*np.sqrt(0.5*(grid['phi_VES'].to_numpy(float)+grid['phi_MT'].to_numpy(float)))
expected_alphas=np.round(np.arange(0.0,1.01,0.1),1)
actual_alphas=np.sort(np.round(grid['alpha'].unique(),1))
if grid.shape[0] != 363 or not np.array_equal(actual_alphas,expected_alphas):
    raise RuntimeError(f'Expected complete 11x33 sweep (363 rows, alpha 0.0...1.0); found {grid.shape[0]} rows and {actual_alphas}.')

joint=grid[(grid.alpha>=0.1-1e-12)&(grid.alpha<=0.9+1e-12)].copy()
lambda_summary=(joint.groupby('lambda',as_index=False)
    .agg(median_field_joint_data_NRMS_pct=('field_joint_data_NRMS_pct','median'),
         q25_field_joint_data_NRMS_pct=('field_joint_data_NRMS_pct',lambda s: s.quantile(.25)),
         q75_field_joint_data_NRMS_pct=('field_joint_data_NRMS_pct',lambda s: s.quantile(.75)),
         median_VES_RMSPE_pct=('VES_RMSPE_pct','median'),
         median_MT_complex_RMSPE_pct=('MT_complex_RMSPE_pct','median'))
    .sort_values('lambda'))
lam_selected=float(lambda_summary.loc[lambda_summary['median_field_joint_data_NRMS_pct'].idxmin(),'lambda'])
if not np.isclose(lam_selected,LAMBDA_STAR,rtol=3e-5,atol=0):
    raise RuntimeError(f'Sweep selects lambda={lam_selected:.12e}, saved Proposed uses {LAMBDA_STAR:.12e}.')
alpha_table=grid[np.isclose(grid['lambda'],lam_selected,rtol=2e-5,atol=0)].copy().sort_values('alpha')
alpha_joint=alpha_table[(alpha_table.alpha>=0.1-1e-12)&(alpha_table.alpha<=0.9+1e-12)]
alpha_selected=float(alpha_joint.loc[alpha_joint['field_joint_data_NRMS_pct'].idxmin(),'alpha'])
if not np.isclose(alpha_selected,ALPHA_STAR,rtol=0,atol=1e-7):
    raise RuntimeError(f'Sweep selects alpha={alpha_selected}, saved Proposed uses {ALPHA_STAR}.')

# Clean manuscript-facing alpha table; no roughness and no phase.
alpha_out=alpha_table[['alpha','lambda','VES_RMSPE_pct','MT_complex_RMSPE_pct','MT_magnitude_RMSPE_pct','weighted_joint_NRMS_pct','field_joint_data_NRMS_pct']].copy()
alpha_out['selected']=np.isclose(alpha_out['alpha'],ALPHA_STAR)
alpha_out.to_csv(OUT/'Table_EXP3_alpha_selection.csv',index=False)
lambda_summary.to_csv(OUT/'Table_EXP3_lambda_selection.csv',index=False)
VES_WEIGHTS=np.asarray([105,0,-262,0,416,0,-746,0,1605,0,-4390,0,13396,0,-27841,0,16448,0,8183,0,2525,0,336,0,225],float)
idx=np.arange(25,dtype=float)
VES_SCALE=np.exp((-10.0+0.5*idx)*np.log(10.0)/4.438)
MU0=4*np.pi*1e-7

def forward_ves(ab2,rho,thk):
    ab2=np.asarray(ab2,float); rho=np.asarray(rho,float); thk=np.asarray(thk,float)
    if len(rho)!=len(thk)+1: raise ValueError('VES len(rho)=len(thk)+1 required')
    up=VES_SCALE[:,None]*ab2[None,:]
    ti=np.ones_like(up)*rho[-1]
    for j in range(len(thk)-1,-1,-1):
        t=np.tanh(thk[j]/up); r=rho[j]; ti=(ti+r*t)/(1+ti*t/r)
    return VES_WEIGHTS@ti/1e4

def forward_mt(freq,rho,thk):
    freq=np.asarray(freq,float); rho=np.asarray(rho,float); thk=np.asarray(thk,float)
    if len(rho)!=len(thk)+1: raise ValueError('MT len(rho)=len(thk)+1 required')
    w=2*np.pi*freq; z=np.sqrt(1j*w*MU0*rho[-1])
    for j in range(len(thk)-1,-1,-1):
        r=rho[j]; h=thk[j]; d=np.sqrt(1j*w*MU0/r); wj=d*r; e=np.exp(-2*h*d); rr=(wj-z)/(wj+z); re=rr*e; z=wj*(1-re)/(1+re)
    return z

PYG_RHO=np.array([41.31002027,59.14722806,128.76125137,207.05573567,142.18580679,59.30823225,37.26592799,51.28137612,99.23969907])
PYG_THK=VES_THK.copy(); PYG_RUNTIME=0.102277314
IPI_RHO=np.array([31.9,372.0,26.6,432.0,1.78]); IPI_THK=np.array([2.0,2.83,13.6,14.9]); IPI_RUNTIME=.48
ZOND_RHO=np.array([38.22,182.50,6516.52,21086.53,25160.73,5879.48,209.08,152935.19,109226.75,73.96,6169.28])
ZOND_THK=np.array([35.,12.,24.,83.,320.,140.,170.,1560.,750.,260.]); ZOND_RUNTIME=np.nan
PYG_VES=forward_ves(AB2,PYG_RHO,PYG_THK); PYG_MT=forward_mt(FREQ,PYG_RHO,PYG_THK)
IPI_VES=forward_ves(AB2,IPI_RHO,IPI_THK); IPI_MT=forward_mt(FREQ,IPI_RHO,IPI_THK)
ZOND_VES=forward_ves(AB2,ZOND_RHO[:2],ZOND_THK[:1]); ZOND_MT=forward_mt(FREQ,ZOND_RHO,ZOND_THK)

def metrics(ves,mt):
    vr=(np.asarray(ves,float)-OBS_VES)/np.maximum(np.abs(OBS_VES),1e-30)
    mr=(np.asarray(mt,complex)-OBS_MT)/np.maximum(np.abs(OBS_MT),1e-30)
    pv=float(np.mean(vr**2)); pm=float(np.mean(np.abs(mr)**2))
    mm=float(np.mean(((np.abs(mt)-np.abs(OBS_MT))/np.maximum(np.abs(OBS_MT),1e-30))**2))
    return {'VES_RMSPE_pct':100*np.sqrt(pv),'MT_complex_RMSPE_pct':100*np.sqrt(pm),'MT_magnitude_RMSPE_pct':100*np.sqrt(mm),'weighted_joint_NRMS_pct':100*np.sqrt(ALPHA_STAR*pv+(1-ALPHA_STAR)*pm)}

methods={
    'Proposed':(PROP_VES,PROP_MT,PROP_RUNTIME),
    'Joint SimPEG L2':(SIM_VES,SIM_MT,SIM_RUNTIME),
    'pyGIMLi':(PYG_VES,PYG_MT,PYG_RUNTIME),
    'IPI2Win':(IPI_VES,IPI_MT,IPI_RUNTIME),
    'ZondMT1D':(ZOND_VES,ZOND_MT,ZOND_RUNTIME),
}
rows=[]
for name,(v,z,t) in methods.items(): rows.append({'Method':name,**metrics(v,z),'Runtime_s':t})
metrics_df=pd.DataFrame(rows)
metrics_df.to_csv(OUT/'Table_EXP3_methods_common_forward.csv',index=False)

# Retain the manually transcribed models and predicted responses as numeric data.
model_dir=ROOT/'RESULTS'/'Experiment_3'/'data_models'
model_dir.mkdir(parents=True,exist_ok=True)
np.savez(model_dir/'field_classical_baselines.npz', ab2=AB2, frequencies=FREQ,
    observed_ves=OBS_VES, observed_mt=OBS_MT,
    pygimli_resistivity=PYG_RHO, pygimli_thicknesses=PYG_THK, pygimli_ves=PYG_VES, pygimli_mt=PYG_MT,
    ipi2win_resistivity=IPI_RHO, ipi2win_thicknesses=IPI_THK, ipi2win_ves=IPI_VES, ipi2win_mt=IPI_MT,
    zondmt1d_resistivity=ZOND_RHO, zondmt1d_thicknesses=ZOND_THK, zondmt1d_ves=ZOND_VES, zondmt1d_mt=ZOND_MT,
    zondmt1d_ves_equivalent_resistivity=ZOND_RHO[:2], zondmt1d_ves_equivalent_thicknesses=ZOND_THK[:1],
    pygimli_runtime_s=PYG_RUNTIME, ipi2win_runtime_s=IPI_RUNTIME, zondmt1d_runtime_s=ZOND_RUNTIME)
print(metrics_df.to_string(index=False))
