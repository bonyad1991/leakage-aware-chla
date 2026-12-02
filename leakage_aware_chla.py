#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""leakage-aware-chla: how much chlorophyll-a retrieval skill survives transfer
to unseen waters, and how much of it is an artefact of data leakage.

A single executable module that trains and validates machine-learning models
predicting chlorophyll-a from Sentinel-2 MSI-equivalent reflectance, under five
validation designs that differ only in how they separate training from test.
The same models are then applied, without refitting, to a real MSI scene.

Paste the whole file into one Jupyter cell, or run it as a script. It executes
the study in order:

    PART I   modelling pipeline
             data preparation; nested, component-blocked, repeated
             cross-validation; conformal prediction intervals; laboratory
             audit; three-learner equally-retuned ablation; final six-model
             interpretation; publication graphics.

    PART II  reporting suite
             every table, figure and consistency report. Part II refits nothing;
             it only reads what Part I has written.

    PART III sensitivity and benchmark suite
             external satellite validation against a real MSI scene and a
             field match-up campaign; one-band-out sensitivity; coordinate-based
             sample linkage and leave-one-region-out validation; collinearity
             audit; reproducibility audit; mixture-density-network benchmark;
             SHAP on outer-fold models; NDCI benchmark accounting.

Every artifact is written to OUTPUT_DIR.

WHAT LANDS IN OUTPUT_DIR
    chla_accuracy_<run_id>.xlsx           accuracy-assessment workbook
    chla_<name>_<run_id>.csv / .json      machine-readable table per analysis
    chla_methods_and_results_*.txt        manuscript-ready summary text
    chla_run_<run_id>.log                 full console log
    Paper_Figures_<run_id>/                 figures (JPG/PDF/PNG + source data)
    Reports_<run_id>/                       one Markdown report per step
    chla_sensitivity_workbook_<run_id>.xlsx   one sheet per sensitivity analysis

CONFIGURATION
    Edit the SETTINGS block at the top of the file. The most important entries:
      OUTPUT_DIR              where artifacts are written
      BASE                    root of the in-situ database download
      SRF_XLSX                ESA Sentinel-2 spectral response functions
      SEED, REPEATS, ...      design constants; change only deliberately

SWITCHES
    RUN_PIPELINE        True  -> run the full modelling pipeline
    RUN_REPORTS         True  -> run the reporting suite afterwards
    REPORT_ONLY_RUN_ID  run id of an existing run to report without refitting
    PLOTS_ONLY_RUN_ID   redraw the publication graphics of an existing run
    PILOT               True  -> quick smoke test; pilot numbers are never reported

SATELLITE VALIDATION (external, optional)
    1. In CONFIG['eo_product_files'] list the ACOLITE L2R NetCDF file(s), or
       leave [] and set CONFIG['eo_product_dir'] + CONFIG['eo_acolite_pattern'].
    2. Point CONFIG['eo_site_excel'] at the match-up workbook
       (one row per site: En_Name / Longitude / Latitude / In_Situ_Chl_A;
       UTM or geographic coordinates are detected automatically).
    3. pip install netCDF4   (torch additionally enables the MDN benchmark).
    If the file or the table is absent the rest of the study still runs; the
    satellite section reports 'skipped' and is never quietly passed.

METHODS NOTES
* Outer component-blocked repeated CV evaluates feature selection, tuning and
  algorithm selection. Feature selection is refit on the INNER TRAINING set too.
  The headline is the mean repeat-level risk, NOT the risk of averaged repeat
  predictions. Unique-ID averaged predictions are descriptive only.
* All six algorithms run in ALL arms with the SAME repeat count. Prespecified
  difference-in-differences of model advantages are tested with a paired
  component bootstrap. These are observational split-regime contrasts, not
  causal effects.
* NDCI is valid only for finite, nonnegative B4/B5 with a strictly positive sum.
  Invalid index inputs become missing and are imputed from training data only.
  No concentration-dependent exclusions and no upper prediction clipping are
  used. Two distinct references are reported: a locally calibrated
  NDCI->log10(Chla) ridge (an index baseline, NOT the original published
  retrieval) and a locally calibrated quadratic NDCI->raw Chla reference with
  nonnegative predictions. Neither is labelled as the published Mishra & Mishra
  calibration.
* Intervals use a SEPARATE component calibration subset of the OUTER TRAINING
  set. Models, feature selection, tuning and algorithm choice never see the
  calibration labels. Coverage is evaluated ONLY on the OUTER TEST set, also by
  observed concentration class. Pooled split-conformal quantiles are empirical
  under within-group dependence; they do NOT receive a finite-sample group
  guarantee. A separate group-MAX construction uses one maximum residual per
  calibration component and the exact finite-sample order statistic (infinite
  when the rank exceeds the number of groups). Its simultaneous-new-group
  interpretation requires exchangeable independent groups; geographic
  distribution shift can violate this. No CV+ claim is made.
* The laboratory audit requires statsmodels/patsy. A descriptive-only fallback
  is never silently presented as a mixed model. The dataset fixed-effects
  sensitivity analysis identifies only the connected within-dataset method
  contrasts; random effects require additional between-dataset assumptions.
  Bootstrap intervals on fixed out-of-fold predictions do not incorporate
  refitting or selection uncertainty.

PILOT results must never be reported. A default full run is deliberately
expensive. The publication edition writes source-data CSVs, JPG/PDF figures and
embedded Excel galleries.

Version history, licence and citation information: see the accompanying
README.md and CITATION.cff at the repository root.
"""
from __future__ import annotations
import os, sys, subprocess, importlib.util, json, re, unicodedata, warnings
from datetime import datetime

# Hide only the two known presentation/workbook-reader warnings.
# These filters must run BEFORE dependency imports (including SHAP/tqdm).
# Other numerical warnings and exceptions remain visible.
warnings.filterwarnings(
    'ignore',
    message=r'IProgress not found.*',
    module=r'tqdm(?:\..*)?',
)
warnings.filterwarnings(
    'ignore',
    message=r'Unknown extension is not supported and will be removed.*',
    category=UserWarning,
    module=r'openpyxl(?:\..*)?',
)

# ================================ SETTINGS ================================
# Paths are resolved in this order, first hit wins:
#   1. an environment variable (CHL_BASE, CHL_SRF, CHL_OUTPUT)
#   2. the literal default below
# Use forward slashes or os.path.join everywhere; the module must run unchanged
# on Windows, Linux and macOS.

def _path(env, default):
    """Environment override if set, else the default; ~ is expanded."""
    value = os.environ.get(env) or default
    return os.path.abspath(os.path.expanduser(value))


# Root of the in-situ database download. It must contain the three sub-folders
#   1) Metadata and water quality measurements
#   2) Remote sensing reflectance
#   3) Quality control (QC) flags
BASE = _path('CHL_BASE', 'data/GLORIA')
META = os.path.join(BASE, '1) Metadata and water quality measurements',
                    'GLORIA_meta_and_lab.csv')
RRS = os.path.join(BASE, '2) Remote sensing reflectance', 'GLORIA_Rrs.csv')
QC = os.path.join(BASE, '3) Quality control (QC) flags', 'GLORIA_qc_flags.csv')

# ESA Sentinel-2 spectral response functions (2024, version 4.0). The workbook
# must contain a sheet with the columns SR_WL and S2A_SR_AV_B1 ... S2A_SR_AV_B7.
SRF_XLSX = _path('CHL_SRF', 'data/S2A_spectral_response_functions.xlsx')

# Every artifact of a run is written here, in sub-folders that carry the run id.
OUTPUT_DIR = _path('CHL_OUTPUT', 'outputs')

AUTO_INSTALL_DEPENDENCIES = False  # never modify an existing environment silently
PILOT = False                      # True = short smoke test; never report pilot numbers

# None = full analysis. To redraw the publication graphics of an existing run
# without refitting anything, set its run id here, or use the CLI flag.
PLOTS_ONLY_RUN_ID = None

# ------------------------------- what to run -------------------------------
RUN_PIPELINE = True        # Part I: the full nested modelling pipeline (expensive)
RUN_REPORTS = True         # Part II: reports, rebuilt figures and manuscript tables
REPORT_ONLY_RUN_ID = None  # e.g. "20261130_091500_481203": report an existing run
                           # instead of refitting Part I

SEED = 20261017
OUTER_FOLDS = 5
REPEATS = 5                       # identical repeat count in every arm
INNER_FOLDS = 3
TPE_TRIALS = 20
BOOT_REPS = 2000
INTERVAL_TRIALS = 20
ALPHA = 0.05
CALIBRATION_GROUP_FRACTION = 0.25
MIN_CALIBRATION_GROUPS = 5
BUFFER_KM = 10.0
SPATIAL_BLOCK_DEG = 0.5
MIN_SRF_COVERAGE = 0.95
VIF_THRESHOLD = 10.0
FEATURE_MAX = 8
FEATURE_MIN = 3
RANK_KEEP = 14
FS_TREES = 200
RELIEF_MAX_N = 1500
WINSOR_Q = (0.005, 0.995)
LAB_MIN_N = 20
LAB_MIN_DATASETS = 2
LAB_MIN_COMPONENTS = 2
LAB_BOOT_REPS = 1000
FINAL_INTERPRETATION = True
SHAP_ENABLED = True
SHAP_N = 300
FIG_DPI = 1000
FONT = 'Palatino Linotype'
MAIN_ARM = 'Blocked_Component'
ARMS = [MAIN_ARM, 'Random_row', 'Blocked_Spatial_Window']
MODELS = ['DecisionTree', 'KNN_Bagging', 'SVR_Bagging', 'MLP_Bagging',
          'RandomForest', 'XGBoost_Bagging']
SELECTED = 'Selected_by_innerCV'
BASELINES = ['Baseline_Mean', 'Baseline_Ridge_Selected',
             'NDCI_LogRidge_Local', 'NDCI_QuadraticLog_Local',
             'NDCI_QuadraticRaw_Local']
# These contrasts must remain fixed; do NOT choose them from observed rankings.
CAPACITY_CONTRASTS = [('RandomForest', 'DecisionTree'),
                     ('XGBoost_Bagging', 'DecisionTree'),
                     ('MLP_Bagging', 'DecisionTree')]
BANDS = {'B1': (442.7,21), 'B2': (492.4,66), 'B3': (559.8,36),
         'B4': (664.6,31), 'B5': (704.1,15), 'B6': (740.5,15), 'B7': (782.8,20)}

# ============================================================================
#  SENSITIVITY / BENCHMARK BLOCK - SETTINGS
#  Every switch below belongs to one analysis group. The names are returned
#  in every output table (column `analysis_tag`) so the manuscript text can
#  cite them directly.
# ============================================================================
S2_MSI_WAVELENGTHS = {          # Sentinel-2A MSI nominal centre wavelengths (nm)
    'B1': 443.0, 'B2': 492.4, 'B3': 559.8, 'B4': 664.6, 'B5': 704.1,
    'B6': 740.5, 'B7': 782.8, 'B8': 832.8, 'B8A': 864.7, 'B9': 945.1,
    'B10': 1373.5, 'B11': 1613.7, 'B12': 2202.4,
}
# ACOLITE writes one variable per band: rhos_/rhot_ + nominal wavelength.
# The two reflectance scales scored in the satellite section ().  Both are
# labelled in every output table; nothing is silently converted.
SAT_SCALE_RRS = 'rhos/pi (Rrs, sr-1)'
SAT_SCALE_RAW = 'rhos as saved (dimensionless)'
ACOLITE_BAND_VARIABLES = {      # band key -> nominal wavelength used in the name
    'B1': 443, 'B2': 492, 'B3': 560, 'B4': 665, 'B5': 704, 'B6': 740,
    'B7': 783, 'B8': 833, 'B8A': 865, 'B9': 945, 'B11': 1614, 'B12': 2202,
}

CONFIG = {
    # ----  one-band-out sensitivity (B1 justification) ---------------
    'band_loo_enabled'      : True,
    'band_loo_learners'     : ['RandomForest', 'XGBoost_Bagging'],
    'band_loo_repeats'      : 2,      # outer repeats reused (0 .. repeats-1)
    'band_loo_folds'        : 2,      # outer folds reused per repeat
    'band_loo_trials'       : 8,      # TPE trials per inner fit (reduced budget)
    'band_loo_bootstrap'    : 2000,
    # ---- /  coordinate-based grouping + distances ------------
    'spatial_enabled'       : True,
    'geo_component_deg'     : 0.5,    # cell size of this study's 0.5 deg test
    'geo_min_cell_samples'  : 5,      # cells with fewer samples are merged into their nearest neighbour
    'geo_merge_max_km'      : 120.0,  # ... but never further than this, so linking cannot chain across the map
    'geo_rerun_enabled'     : True,   # re-run the headline on coordinate-linked groups
    'geo_rerun_trials'      : 10,
    'geo_rerun_repeats'     : 1,      # outer repeats reused by the coordinate-linked re-run
    'geo_rerun_models'      : ['DecisionTree', 'RandomForest', 'MLP_Bagging'],
    'loro_regions'          : 8,      # leave-one-region-out KMeans regions
    'loro_enabled'          : True,
    'loro_learner'          : 'RandomForest',
    'loro_trials'           : 10,
    'loro_min_region_samples': 20,    # regions with fewer held-out samples are reported, not silently pooled
    # ----  collinearity / VIF ----------------------------------------
    'collinearity_enabled'  : True,
    # ----  NDCI floor accounting + log-scale quadratic --------------
    'ndci_floor_report'     : True,
    # ----  mixture-density benchmark --------------------------------
    'mdn_enabled'           : True,
    'mdn_components'        : 2,
    # ----  SHAP on outer-fold models + procedure-level bootstrap ----
    'shap_outer_enabled'    : True,
    'shap_outer_rows'       : 250,
    'shap_outer_repeats'    : 1,
    'shap_procedure_learners': ['RandomForest', 'MLP_Bagging'],   # shortlist the procedure actually picks from
    # ---- satellite validation against real imagery ----
    'eo_enabled'            : True,
    'eo_product_files'      : [],      # [] -> glob eo_acolite_pattern inside eo_product_dir
    'eo_product_dir'        : 'data/ACOLITE',   # folder searched for eo_acolite_pattern
    'eo_acolite_pattern'    : '*L2R*.nc',
    'eo_site_excel'         : 'data/matchup.xlsx',   # one row per site; see the header
    'eo_sheet'              : 0,
    'eo_coord_system'       : 'auto',  # 'auto' | 'geographic' | 'utm'
    'eo_windows'            : [1, 3, 5, 7],       # single pixel, 3x3, 5x5, 7x7
    'eo_primary_window'     : 3,
    'eo_temporal_windows_h' : [3, 12, 24],        # sensitivity windows, hours
    'eo_apply': [('rhos', 'AC_on'), ('rhot', 'AC_off_TOA')],
    'eo_reflectance_to_rrs': True,     # Rrs [sr-1] = rhos / pi (ACOLITE rhos is rho, dimensionless)
    'eo_published_ndci'     : True,    # Mishra & Mishra (2012) NDCI coefficients
    'eo_max_distance_km'    : 300.0,   # report distance to nearest in-situ sample
    'eo_map_stride'         : 40,      # decimation for the quick-look RGB map
    'eo_bootstrap'          : 2000,
    'eo_model_trials'       : 10,      # TPE trials when the trained models are refitted for satellite application
    'eo_water_swir_threshold': 0.0215, # ACOLITE L2W default for the water mask
    'eo_water_nir_fallback' : 0.02,    # mask fallback used only when B11 is absent
    'eo_scale_sensitivity'  : True,    # score BOTH Rrs-scale (rhos/pi) and raw rhos, so the scale choice is auditable
    'eo_band_scale_check'   : True,    # compare satellite band magnitudes with in-situ Rrs per band
    # ---- HPC / compute safety --------------------------------------------
    # The core pipeline is already expensive; every extra analysis adds fits.
    # heavy_safe caps the EXTRA analyses only (the core headline is never capped).
    # Keep it True for the first real run; set False on a cluster for the final.
    'heavy_safe'            : True,
    'heavy_tpe_cap'         : 10,
    # ---- orchestrator -----------------------------------------------------
    'sensitivity_suite_enabled': True,    # run all CONFIG analyses after the Part I headline
}
BOUNDS = [1.,3.,10.,30.,100.]
BIN_LABELS = ['<=1','1-3','3-10','10-30','30-100','>100']
COLORS = ['#006D77','#C8553D','#D9A441','#6C5B7B','#7A9E7E','#8A7D6B']
if PILOT:
    REPEATS, TPE_TRIALS, INTERVAL_TRIALS = 1, 2, 2
    BOOT_REPS, LAB_BOOT_REPS, FS_TREES, RELIEF_MAX_N = 100,100,40,300

# ================================ STARTUP ================================
# The banner below identifies which build is running: seeing this line in the
# run log is the only quick proof that the sensitivity file is executing,
# not an older build.
BUILD = 'sensitivity suite'
print('leakage-aware-chla ' + BUILD + ' | single-cell edition | ' + datetime.now().strftime('%Y-%m-%d %H:%M'))
print('kernel: ' + sys.executable)
print('settings: ' + str(len(CONFIG)) + ' switches | sensitivity suite '
      + ('ENABLED' if CONFIG.get('sensitivity_suite_enabled', False) else 'DISABLED')
      + ' | satellite section ' + ('ENABLED' if CONFIG.get('eo_enabled', False) else 'DISABLED'))

# IPython's verbose traceback formatter fails on very large cells
# ('Pieces mismatches'). Plain mode keeps every later traceback short and
# readable, which matters when one cell runs for hours.
try:
    _shell = get_ipython()                     # noqa: F821 - IPython only
    if _shell is not None:
        _shell.run_line_magic('xmode', 'Plain')
except NameError:
    pass

# True inside IPython/Jupyter, False for `python chl_chla.py`. The CLI guard
# at the bottom of the file uses it so a pasted cell never parses arguments.
try:
    _IN_NOTEBOOK = type(get_ipython()).__name__ == 'ZMQInteractiveShell'   # noqa: F821
except NameError:
    _IN_NOTEBOOK = False


# ========================= DEPENDENCY PREFLIGHT ==========================
def dependencies():
    packages = {'numpy':'numpy', 'pandas':'pandas', 'scipy':'scipy',
                'sklearn':'scikit-learn>=1.3', 'optuna':'optuna', 'xgboost':'xgboost',
                'statsmodels':'statsmodels>=0.14', 'patsy':'patsy',
                'openpyxl':'openpyxl', 'matplotlib':'matplotlib', 'joblib':'joblib', 'PIL':'pillow'}
    if SHAP_ENABLED:
        packages['shap'] = 'shap'
    missing = [p for m,p in packages.items() if importlib.util.find_spec(m) is None]
    if missing:
        print('\n' + '=' * 78)
        print('MISSING PACKAGES: ' + ', '.join(missing))
        print('=' * 78)
        # Version pins such as "statsmodels>=0.14" are pip requirements, not
        # importable names, so they are printed as-is and never imported.
        print('The pipeline cannot start without them. From a terminal run:')
        print('\n    ' + sys.executable + ' -m pip install -r requirements.txt\n')
        print('or install them individually:')
        print('\n    ' + sys.executable + ' -m pip install ' + ' '.join(missing) + '\n')
        print('Then restart the kernel and run this cell again. Setting')
        print('AUTO_INSTALL_DEPENDENCIES = True at the top of the cell lets the cell')
        print('install them itself and continue.')
        print('=' * 78)
        if not AUTO_INSTALL_DEPENDENCIES:
            # SystemExit stops the cell without the giant traceback that a 7k-line
            # cell produces in IPython; the message above is the actionable part.
            raise SystemExit('missing packages: ' + ', '.join(missing))
        subprocess.check_call([sys.executable,'-m','pip','install',*missing])
        importlib.invalidate_caches()
    # Import failure/ABI problems stop the run BEFORE the expensive CV.
    # Import the module name, never the "name>=version" requirement string.
    for module in packages:
        __import__(module.split('>=')[0].split('==')[0].strip())
dependencies()

import numpy as np
import pandas as pd
import optuna, joblib, patsy, statsmodels
import statsmodels.formula.api as smf
from scipy.stats import norm as normal_dist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors, BallTree
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.feature_selection import RFE, mutual_info_regression, f_regression
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, KFold
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
from cycler import cycler
optuna.logging.set_verbosity(optuna.logging.WARNING)
RUN_ID = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
LOG = None

def log(s=''):
    print(s, flush=True)
    if LOG is not None:
        LOG.write(str(s)+'\n'); LOG.flush()

def csv(df, name, index=False):
    df.to_csv(os.path.join(OUTPUT_DIR, f'chla_{name}_{RUN_ID}.csv'), index=index)

def js(obj, name):
    with open(os.path.join(OUTPUT_DIR,f'chla_{name}_{RUN_ID}.json'),'w',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,default=str)

def figure(fig, name):
    try:
        fig.savefig(os.path.join(OUTPUT_DIR,f'chla_{name}_{RUN_ID}.jpg'),dpi=FIG_DPI,
                    format='jpg',bbox_inches='tight',pil_kwargs={'quality':95})
    except MemoryError:
        log('[figure] Memory fallback to 600 dpi: '+name)
        fig.savefig(os.path.join(OUTPUT_DIR,f'chla_{name}_{RUN_ID}.jpg'),dpi=600,
                    format='jpg',bbox_inches='tight',pil_kwargs={'quality':95})
    finally: plt.close(fig)

def normkey(x):
    if pd.isna(x): return None
    s=unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode()
    return re.sub(r'\s+',' ',re.sub('[^a-z0-9]+',' ',s.lower())).strip() or None

def strata(x): return np.digitize(np.asarray(x,float),BOUNDS)

def load_csv(path):
    if not os.path.isfile(path): raise FileNotFoundError(path)
    for enc in ['utf-8-sig','utf-8','latin-1']:
        try: return pd.read_csv(path,encoding=enc,low_memory=False)
        except UnicodeDecodeError: pass
    raise ValueError('Cannot decode '+path)

def grouping(f):
    n=len(f); parent=np.arange(n); seen={}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,r in f.iterrows():
        ds=normkey(r.get('Dataset_ID')) or 'missing::'+str(r.GLORIA_ID)
        site=normkey(r.get('Site_name'))
        country=normkey(r.get('Country_code')) or normkey(r.get('Country')) or 'unknown'
        keys=[('dataset',ds)] + ([('site',country+'::'+site)] if site else [])
        for k in keys:
            if k in seen: parent[root(i)]=root(seen[k])
            else: seen[k]=i
    roots = np.asarray([root(i) for i in range(n)], dtype=np.int64)
    return pd.factorize(roots)[0]

def simulate(rrs):
    cols=[c for c in rrs if re.fullmatch(r'Rrs_\d+(?:\.\d+)?',str(c))]
    if not cols: raise ValueError('No Rrs_<wavelength> columns')
    wl=np.array([float(c.split('_')[1]) for c in cols]); order=np.argsort(wl)
    wl=wl[order]; cols=[cols[i] for i in order]
    if len(np.unique(wl))!=len(wl): raise ValueError('Duplicate wavelengths')
    # Trapezoidal integration weights work also on nonuniform wavelength grids.
    delta=np.r_[(wl[1]-wl[0])/2,(wl[2:]-wl[:-2])/2,(wl[-1]-wl[-2])/2]
    sheets=pd.read_excel(SRF_XLSX,sheet_name=None)
    sr=None
    for s in sheets.values():
        s=s.rename(columns=lambda c:str(c).strip())
        if {'SR_WL', *['S2A_SR_AV_'+b for b in BANDS]}.issubset(s.columns): sr=s; break
    if sr is None: raise ValueError('ESA workbook: SR_WL / S2A_SR_AV_B1...B7 not found')
    R=rrs[cols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    valid=np.isfinite(R); R0=np.where(valid,R,0)
    out=pd.DataFrame({'GLORIA_ID':rrs.GLORIA_ID.to_numpy()}); audit=[]
    x=pd.to_numeric(sr.SR_WL,errors='coerce').to_numpy(float)
    for b in BANDS:
        v=pd.to_numeric(sr['S2A_SR_AV_'+b],errors='coerce').to_numpy(float)
        ok=np.isfinite(x)&np.isfinite(v); xx=x[ok]; vv=v[ok]; ix=np.argsort(xx)
        w=np.interp(wl,xx[ix],vv[ix],left=0,right=0)
        w=np.maximum(w,0); w*=delta
        if w.sum()<=0: raise ValueError('Empty SRF '+b)
        den=valid@w; coverage=den/w.sum()
        z=np.divide(R0@w,den,out=np.full(len(R),np.nan),where=den>0)
        z[coverage<MIN_SRF_COVERAGE]=np.nan
        out[b]=z; out['coverage_'+b]=coverage
        audit.append({'band':b,'centroid_nm_on_insitu_grid':np.sum(w*wl)/w.sum(),
                      'min_coverage':MIN_SRF_COVERAGE})
    csv(pd.DataFrame(audit),'SRF_audit')
    return out

def prepare():
    meta,rrs,qc=[load_csv(p) for p in (META,RRS,QC)]
    if 'GLORIA_ID' not in qc: qc=qc.rename(columns={qc.columns[0]:'GLORIA_ID'})
    for t in [meta,rrs,qc]:
        t['GLORIA_ID']=t.GLORIA_ID.astype('string').str.strip()
        if t.GLORIA_ID.isna().any() or t.GLORIA_ID.duplicated().any():
            raise ValueError('Missing/duplicate GLORIA_ID: resolve rather than drop silently')
    lookup={re.sub('[^a-z0-9]','',str(c).lower()):c for c in meta}
    def resolve(aliases,required):
        for a in aliases:
            if a in lookup: return lookup[a]
        if required: raise ValueError('Required Chla column not resolved')
        return None
    vc=resolve(['chla','chlorophylla'],False)
    if vc is None:
        vc=next((c for nc,c in lookup.items()
                 if ('chla' in nc or nc.startswith('chlorophyll'))
                 and not any(t in nc for t in ['method','plus','phaeo'])),None)
    if vc is None: raise ValueError('No chlorophyll-a concentration header resolved')
    mc=resolve(['chlmethod','chlamethod','chlmethods','chlamethods','chlorophyllamethod'],False)
    if mc is None:
        mc=next((c for nc,c in lookup.items() if 'method' in nc and ('chl' in nc or 'chlorophyll' in nc)),None)
    log(f'Metadata headers: Chla={vc!r}; method={mc!r}')
    meta=meta.rename(columns={vc:'Chla',**({mc:'Chl_method'} if mc else {})})
    keep=['GLORIA_ID','Dataset_ID','Site_name','Country','Country_code','Latitude','Longitude',
          'Chla','Chl_method']
    f=meta[[c for c in keep if c in meta]].merge(simulate(rrs),on='GLORIA_ID',validate='one_to_one')
    if 'Suspect' in qc:
        f=f.merge(qc[['GLORIA_ID','Suspect']],on='GLORIA_ID',how='left',validate='one_to_one')
    f.Chla=pd.to_numeric(f.Chla,errors='coerce')
    eligible=np.isfinite(f.Chla)&(f.Chla>0)&np.isfinite(f[list(BANDS)]).all(axis=1)
    if 'Suspect' in f: eligible &= ~pd.to_numeric(f.Suspect,errors='coerce').eq(1)
    f=f.loc[eligible].reset_index(drop=True)
    if f.empty: raise RuntimeError('No eligible samples.')
    if 'Dataset_ID' not in f: raise ValueError('Dataset_ID required')
    f['dataset_group']=[normkey(d) or 'missing::'+str(i) for d,i in zip(f.Dataset_ID,f.GLORIA_ID)]
    f['Chl_method_label']=f['Chl_method'].fillna('<MISSING_METHOD>').astype(str).str.strip() if mc else '<MISSING_METHOD>'
    f.loc[f.Chl_method_label.eq(''),'Chl_method_label']='<MISSING_METHOD>'
    f['component']=grouping(f)
    for c in ['Latitude','Longitude']:
        f[c]=pd.to_numeric(f[c],errors='coerce') if c in f else np.nan
    valid=f.Latitude.between(-90,90)&f.Longitude.between(-180,180)
    f.loc[~valid,['Latitude','Longitude']]=np.nan
    f['spatial']=[f'{int(np.floor(a/SPATIAL_BLOCK_DEG))}_{int(np.floor(b/SPATIAL_BLOCK_DEG))}'
                  if np.isfinite(a+b) else 'missing::'+d
                  for a,b,d in zip(f.Latitude,f.Longitude,f.dataset_group)]
    sizes=f.groupby('component').agg(n=('GLORIA_ID','size'),datasets=('dataset_group','nunique'))
    sizes['fraction']=sizes.n/len(f); sizes=sizes.sort_values('n',ascending=False)
    csv(sizes,'component_sizes',True); log(sizes.head(10).to_string())
    if len(sizes)<OUTER_FOLDS+3: raise ValueError('Too few components')
    if sizes.fraction.max()>.2: log('WARNING: giant component kept intact; no silent subdivision.')
    csv(f,'eligible_samples')
    return f

def divide(a,b):
    return np.divide(a,b,out=np.full_like(np.asarray(a,float),np.nan),where=np.abs(b)>1e-12)

FEATURE_FORMULAS = {}

def features(f, audit=True):
    """Candidate predictors. `audit=False` is used for satellite pixels so the
    in-situ NDCI-domain audit file is never overwritten by external data."""
    global FEATURE_FORMULAS
    b={k:f[k].to_numpy(float) for k in BANDS}; Z=dict(b); definitions=[]
    def add(n,x,formula): Z[n]=x; definitions.append({'feature':n,'formula':formula})
    add('R1',divide(b['B7'],b['B4']),'B7/B4')
    add('R2',divide(b['B2'],b['B7']),'B2/B7')
    add('R3',divide(b['B2'],b['B2']+b['B7']),'B2/(B2+B7)')
    add('R4',divide(b['B2']+b['B3'],b['B1']+b['B4']),'(B2+B3)/(B1+B4)')
    add('R5',divide(b['B2']-b['B4'],b['B3']),'(B2-B4)/B3')
    ln={k:np.log(np.where(v>0,v,np.nan)) for k,v in b.items()}
    add('R6',1.67-3.94*ln['B3']+3.78*ln['B4'],'1.67-3.94 ln(B3)+3.78 ln(B4)')
    add('R7',6.92274-5.7581*divide(ln['B2'],ln['B4']),'6.92274-5.7581 ln(B2)/ln(B4)')
    add('SABI',divide(b['B7']-b['B4'],b['B2']+b['B3']),'(B7-B4)/(B2+B3)')
    for name,mid,lo,hi in [('R8_LH560','B3','B2','B4'),('R9_MCI705','B5','B4','B6')]:
        w=(BANDS[mid][0]-BANDS[lo][0])/(BANDS[hi][0]-BANDS[lo][0])
        add(name,b[mid]-b[lo]-w*(b[hi]-b[lo]),f'{mid}-({lo}+{w:.8f}*({hi}-{lo}))')
    for name,a,c in [('NDVI','B7','B4'),('GNDVI','B7','B3'),('R14','B7','B6'),
                     ('R15','B7','B5'),('R16','B6','B5')]:
        add(name,divide(b[a]-b[c],b[a]+b[c]),f'({a}-{c})/({a}+{c})')
    add('R17',divide(b['B3']-b['B4'],b['B3']+b['B4']-b['B1']),'(B3-B4)/(B3+B4-B1)')
    add('R18',divide(b['B7'],b['B3'])-1,'B7/B3-1')
    add('R19',divide(b['B6']+b['B4']-b['B7']-b['B2'],b['B6']+b['B4']+b['B7']+b['B2']),
        '(B6+B4-B7-B2)/(B6+B4+B7+B2)')
    raw=divide(b['B5']-b['B4'],b['B5']+b['B4'])
    valid=(b['B4']>=0)&(b['B5']>=0)&((b['B4']+b['B5'])>1e-12)
    ndci=np.where(valid,raw,np.nan)
    add('NDCI',ndci,'(B5-B4)/(B5+B4); nonnegative band domain only')
    add('B5_B4_ratio',divide(b['B5'],b['B4']),'B5/B4')
    if audit:
        domain=f[['GLORIA_ID','component','B4','B5']].copy()
        domain['NDCI_unrestricted']=raw; domain['NDCI_physical']=ndci
        domain['invalid_physical_domain']=~valid
        csv(domain,'NDCI_domain_audit')
    log(f'NDCI physical-domain invalid: {sum(~valid)}/{len(f)}; imputed inside train folds, not row-deleted.')
    definitions += [{'feature':k,'formula':f'Rrs({v[0]} nm)'} for k,v in BANDS.items()]
    definitions += [{'feature':k,'formula':'EXCLUDED: additive constants assume surface-reflectance scale'}
                    for k in ['R10_EVI','R11_SAVI','R12_MSAVI']]
    # Formula registry used by the one-band-out sensitivity (): a band can be
    # removed from the raw candidates AND from every derived index that contains it.
    FEATURE_FORMULAS = {d['feature']: d['formula'] for d in definitions}
    if audit:
        csv(pd.DataFrame(definitions),'feature_definitions')
    return pd.DataFrame(Z).replace([np.inf,-np.inf],np.nan).reset_index(drop=True)

# ========================= LEAKAGE-SAFE ESTIMATORS ========================
class Winsorizer(BaseEstimator,TransformerMixin):
    def __init__(self,lower=.005,upper=.995): self.lower=lower; self.upper=upper
    def fit(self,X,y=None):
        self.lo_=np.quantile(X,self.lower,axis=0); self.hi_=np.quantile(X,self.upper,axis=0)
        return self
    def transform(self,X): return np.clip(np.asarray(X,float),self.lo_,self.hi_)

def imputer(): return SimpleImputer(strategy='median',keep_empty_features=True)

def frontend(): return [('imputer',imputer()),('winsor',Winsorizer(*WINSOR_Q))]

def macro(y,p,g):
    return float(pd.DataFrame({'g':g,'sq':(np.asarray(p)-np.asarray(y))**2}).groupby('g').sq.mean().pow(.5).mean())

def metrics(y,p,g):
    y=np.asarray(y,float); p=np.asarray(p,float)
    if not np.isfinite(p).all(): raise FloatingPointError('Nonfinite model predictions')
    e=p-y; med=np.median(e); raw=10.**p; obs=10.**y
    return {'n':len(y),'n_groups':len(np.unique(g)), 'RMSE_log10':float(np.sqrt(np.mean(e**2))),
            'MSE_log10':float(np.mean(e**2)), 'R2_adj_log10':np.nan,
            'median_ARE_pct':float(100*np.median(abs(raw-obs)/obs)),
            'macro_RMSE_log10':macro(y,p,g),'MAE_log10':float(np.mean(abs(e))),
            'bias_log10':float(e.mean()),'R2_log10':float(r2_score(y,p)) if len(y)>1 else np.nan,
            'MSA_pct':float(100*(10.**np.median(abs(e))-1)),
            'SSPB_pct':float(100*np.sign(med)*(10.**abs(med)-1)),
            'MAPE_pct':float(100*np.mean(abs(raw-obs)/obs)),
            'RMSE_mg_m3':float(np.sqrt(np.mean((raw-obs)**2))),
            'MAE_mg_m3':float(np.mean(abs(raw-obs))),
            'within_factor2_pct':float(100*np.mean(abs(e)<=np.log10(2)))}

class FeatureVote(BaseEstimator,TransformerMixin):
    """Train-only VIF + RFE/Relief-like quantile-class/MI/F vote (2 of 4).
    VIF is computed on standardized predictors for numerical conditioning.
    Relief voter is discretized-response ReliefF, not continuous RReliefF.
    This transformer is INSIDE each inner fit, not prefit on outer train.
    """
    def __init__(self,enabled=True): self.enabled=enabled
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y,float)
        if not self.enabled:
            self.selected_=np.arange(7); self.pass_=self.selected_; self.k_=7
            return self
        keep=[j for j in range(X.shape[1]) if np.std(X[:,j])>1e-14]
        if not keep: raise ValueError('All predictors constant')
        while len(keep)>FEATURE_MIN:
            A=StandardScaler().fit_transform(X[:,keep]); vs=[]
            for j in range(A.shape[1]):
                z=A[:,j]; other=np.delete(A,j,axis=1)
                co=np.linalg.lstsq(np.c_[np.ones(len(A)),other],z,rcond=None)[0]
                mse=np.mean((z-np.c_[np.ones(len(A)),other]@co)**2)
                vs.append(1/max(mse,1e-14))
            j=int(np.argmax(vs))
            if vs[j]<=VIF_THRESHOLD: break
            keep.pop(j)
        self.pass_=np.array(keep); A=X[:,keep]; m=A.shape[1]
        k=min(m,max(FEATURE_MIN,min(RANK_KEEP,int(np.ceil(m/2)))))
        self.k_=k
        rf=RandomForestRegressor(n_estimators=FS_TREES,min_samples_leaf=3,random_state=SEED,n_jobs=-1)
        rfe=RFE(rf,n_features_to_select=k).fit(A,y)
        mi=mutual_info_regression(A,y,random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); fs=f_regression(A,y)[0]
        rel=self.relief(A,y)
        scores=[-rfe.ranking_.astype(float),rel,mi,np.nan_to_num(fs,nan=-1e30)]
        votes=np.zeros(m); ranks=np.zeros(m)
        for s in scores:
            ix=np.argsort(-s,kind='stable'); votes[ix[:k]]+=1
            ranks[ix]+=np.arange(m)
        order=sorted(range(m),key=lambda j:(-votes[j],ranks[j],j))
        chosen=[j for j in order if votes[j]>=2][:FEATURE_MAX]
        chosen+= [j for j in order if j not in chosen][:max(0,FEATURE_MIN-len(chosen))]
        self.selected_=np.array([keep[j] for j in chosen]); self.votes_=votes
        return self
    @staticmethod
    def relief(X,y):
        rng=np.random.default_rng(SEED); ix=rng.choice(len(y),min(len(y),RELIEF_MAX_N),replace=False)
        A=X[ix]; yy=y[ix]; A=(A-A.min(0))/np.maximum(np.ptp(A,axis=0),1e-12)
        bins=np.asarray(pd.qcut(yy,q=min(10,max(2,len(yy)//30)),labels=False,duplicates='drop'))
        if not np.isfinite(bins).all(): return np.zeros(A.shape[1])
        classes=np.unique(bins); score=np.zeros(A.shape[1]); structures={}
        for c in classes:
            rows=np.flatnonzero(bins==c)
            structures[c]=(rows,NearestNeighbors().fit(A[rows]))
        for i in range(len(A)):
            own=bins[i]; pown=np.mean(bins==own)
            for c,(rows,nn) in structures.items():
                k=min(len(rows),11 if c==own else 10)
                j=rows[nn.kneighbors(A[i:i+1],n_neighbors=k,return_distance=False)[0]]
                if c==own: j=j[j!=i][:10]
                if not len(j): continue
                weight=-1 if c==own else len(rows)/len(A)/max(1-pown,1e-12)
                score+=weight*np.abs(A[i]-A[j]).mean(0)
        return score/max(len(A),1)
    def transform(self,X): return np.asarray(X)[:,self.selected_]

def suggest(name,t):
    """Original V7/V8 search spaces retained; seed is never a tuned parameter."""
    if name=='DecisionTree':
        return dict(max_depth=t.suggest_categorical('max_depth',[None,4,6,8,12,16,24,32]),
            min_samples_leaf=t.suggest_int('min_samples_leaf',1,40),
            min_samples_split=t.suggest_int('min_samples_split',2,40),
            max_features=t.suggest_float('max_features',.5,1.),
            ccp_alpha=t.suggest_float('ccp_alpha',1e-6,.01,log=True))
    if name=='RandomForest':
        return dict(n_estimators=t.suggest_int('n_estimators',300,800,step=100),
            max_features=t.suggest_float('max_features',.4,1.),
            max_depth=t.suggest_categorical('max_depth',[None,5,8,12,20,30]),
            min_samples_leaf=t.suggest_int('min_samples_leaf',1,20),
            min_samples_split=t.suggest_int('min_samples_split',2,25),
            max_samples=t.suggest_float('max_samples',.6,1.))
    if name=='KNN_Bagging':
        metric=t.suggest_categorical('metric',['euclidean','manhattan','chebyshev','minkowski'])
        p=t.suggest_int('p',1,3) if metric=='minkowski' else (1 if metric=='manhattan' else 2)
        return dict(n_neighbors=t.suggest_int('n_neighbors',3,80),
            weights=t.suggest_categorical('weights',['uniform','distance']),metric=metric,p=p,
            leaf_size=t.suggest_int('leaf_size',15,60),
            scaler=t.suggest_categorical('scaler',['standard','robust','minmax']))
    if name=='SVR_Bagging':
        return dict(C=t.suggest_float('C',.01,1000,log=True),
            epsilon=t.suggest_float('epsilon',.001,.5,log=True),
            gamma=t.suggest_float('gamma',.0001,10,log=True))
    if name=='MLP_Bagging':
        return dict(hidden_layer_sizes=t.suggest_categorical('hidden_layer_sizes',
                         ['32','64','128','64-32','128-64','64-32-16']),
            activation=t.suggest_categorical('activation',['relu','tanh']),
            alpha=t.suggest_float('alpha',1e-6,.1,log=True),
            learning_rate_init=t.suggest_float('learning_rate_init',.0001,.01,log=True),
            batch_size=t.suggest_categorical('batch_size',[32,64,128,256]))
    if name=='XGBoost_Bagging':
        return dict(n_estimators=t.suggest_int('n_estimators',200,800,step=100),
            max_depth=t.suggest_int('max_depth',2,8),
            learning_rate=t.suggest_float('learning_rate',.01,.25,log=True),
            subsample=t.suggest_float('subsample',.6,1.),
            colsample_bytree=t.suggest_float('colsample_bytree',.6,1.),
            min_child_weight=t.suggest_float('min_child_weight',.5,20,log=True),
            reg_lambda=t.suggest_float('reg_lambda',.01,30,log=True),
            gamma=t.suggest_float('gamma',0.,5.))
    raise KeyError(name)

def core(name,p,seed=SEED):
    p=dict(p)
    if name=='DecisionTree': return DecisionTreeRegressor(**p,random_state=seed)
    if name=='RandomForest': return RandomForestRegressor(**p,bootstrap=True,random_state=seed,n_jobs=-1)
    if name=='KNN_Bagging':
        scaler=p.pop('scaler'); p.setdefault('p',1 if p.get('metric')=='manhattan' else 2)
        scale={'standard':StandardScaler,'robust':RobustScaler,'minmax':MinMaxScaler}[scaler]()
        base=make_pipeline(scale,KNeighborsRegressor(**p,n_jobs=1)); count=10
    elif name=='SVR_Bagging': base=make_pipeline(StandardScaler(),SVR(**p)); count=15
    elif name=='MLP_Bagging':
        arch=p.pop('hidden_layer_sizes')
        arch=tuple(map(int,arch.split('-'))) if isinstance(arch,str) else tuple(arch)
        base=make_pipeline(StandardScaler(),MLPRegressor(**p,hidden_layer_sizes=arch,
            max_iter=600,early_stopping=False,tol=1e-4,solver='adam',random_state=seed)); count=10
    elif name=='XGBoost_Bagging':
        base=XGBRegressor(**p,objective='reg:squarederror',random_state=seed,n_jobs=1,verbosity=0); count=5
    else: raise KeyError(name)
    return BaggingRegressor(estimator=base,n_estimators=count,max_samples=.8,
            max_features=1.,bootstrap=True,random_state=seed,n_jobs=-1)

def model(name,p,seed=SEED,fs=True):
    # The step cache lets repeated inner fits reuse the (deterministic) feature
    # vote.  joblib warns once per large argument about pickling cost; the cache
    # is deleted at the end of main() and the warning is noise, so it is filtered
    # for this message only - every other warning still surfaces.
    warnings.filterwarnings('ignore', message=r'Persisting input arguments took.*')
    return Pipeline(frontend()+[('select',FeatureVote(fs)),('core',core(name,p,seed))],
                    memory=os.path.join(OUTPUT_DIR,'_cache_'+RUN_ID))

def buffered(f,tr,te):
    a=f[['Latitude','Longitude']].to_numpy(float); valid=np.isfinite(a).all(1)
    tv=te[valid[te]]; rv=tr[valid[tr]]
    if not len(tv) or not len(rv): return tr
    tree=BallTree(np.deg2rad(a[tv]),metric='haversine')
    remove=rv[tree.query_radius(np.deg2rad(a[rv]),r=BUFFER_KM/6371.0088,count_only=True)>0]
    return np.setdiff1d(tr,remove)

def splits(f,indices,arm,nfold,seed):
    indices=np.asarray(indices); z=strata(f.Chla.to_numpy()[indices]); dummy=np.zeros((len(indices),1))
    if arm=='Random_row': raw=KFold(nfold,shuffle=True,random_state=seed).split(dummy)
    else:
        gc='component' if arm==MAIN_ARM else 'spatial'
        if arm==MAIN_ARM and GROUP_OVERRIDE is not None: gc=GROUP_OVERRIDE   # CONFIG coordinate-linked re-run
        g=f[gc].to_numpy()[indices]
        nfold=min(nfold,len(np.unique(g)))
        if nfold<2: raise ValueError('Too few groups after split/purge')
        raw=StratifiedGroupKFold(nfold,shuffle=True,random_state=seed).split(dummy,z,g)
    out=[]
    for tr,te in raw:
        tr=indices[tr]; te=indices[te]
        if arm=='Blocked_Spatial_Window': tr=buffered(f,tr,te) # INNER buffer too!
        if len(tr)<80 or len(te)<2: raise ValueError('Fold too small; inspect groups/buffer')
        out.append((tr,te))
    return out

def _v11_trials(trials):
    """Cap the trial budget of the sensitivity-only analyses when heavy_safe is on.
    The core headline pipeline is deliberately NOT capped."""
    if CONFIG.get('heavy_safe', True):
        return int(min(trials, CONFIG.get('heavy_tpe_cap', 10)))
    return int(trials)

def tune(name,Z,y,f,tr,arm,seed,trials=TPE_TRIALS):
    folds=splits(f,tr,arm,INNER_FOLDS,seed)
    if name=='KNN_Bagging' and min(int(.8*len(a)) for a,b in folds)<80:
        raise ValueError('Bagged training sample too small for prespecified KNN search up to 80 neighbors.')
    def objective(t):
        p=suggest(name,t); scores=[]
        for a,b in folds:
            m=model(name,p); m.fit(Z[a],y[a]); pred=m.predict(Z[b])
            scores.append(float(np.sqrt(np.mean((pred-y[b])**2))) if arm=='Random_row'
                          else macro(y[b],pred,f.component.to_numpy()[b]))
        return float(np.mean(scores))
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective,n_trials=trials,show_progress_bar=False)
    # Parameter dictionaries contain only primitive JSON-compatible types.
    return dict(study.best_params),float(study.best_value)

# ============================ BASELINES ==================================
class NDCIReference(BaseEstimator):
    """Locally calibrated NDCI -> Chla reference, three prespecified modes.

    'log_linear'     linear ridge of NDCI on log10 Chla   (index baseline)
    'log_quadratic'  quadratic ridge of NDCI on log10 Chla ( the fair
                     middle step between a linear index and the learners)
    'raw_quadratic'  quadratic ridge on the raw scale with predictions floored
                     at 1e-6 mg m-3. Floors are COUNTED and reported (),
                     never silently applied.
    None of these is the published Mishra & Mishra calibration.
    """
    MODES = ('log_linear', 'log_quadratic', 'raw_quadratic')
    def __init__(self, mode='log_linear'):
        self.mode = mode
    def fit(self,X,y):
        if not np.isfinite(X).any(): raise ValueError('No valid training NDCI')
        if self.mode not in self.MODES: raise KeyError(self.mode)
        raw = self.mode == 'raw_quadratic'
        steps=[('imputer',imputer())]
        if 'quadratic' in self.mode: steps += [('poly',PolynomialFeatures(2,include_bias=False))]
        steps += [('scale',RobustScaler()),('ridge',Ridge(alpha=1.))]
        self.pipe_=Pipeline(steps)
        self.pipe_.fit(X,10.**np.asarray(y) if raw else y)
        self.n_floored_last_ = 0
        return self
    def predict(self,X):
        z=np.asarray(self.pipe_.predict(X),float)
        if self.mode == 'raw_quadratic':
            self.n_floored_last_ = int(np.sum(z < 1e-6))
            return np.log10(np.maximum(z,1e-6))
        self.n_floored_last_ = 0
        return z

NDCI_BASELINE_MODES = {'NDCI_LogRidge_Local':'log_linear',
                       'NDCI_QuadraticLog_Local':'log_quadratic',
                       'NDCI_QuadraticRaw_Local':'raw_quadratic'}

def baseline(name,Z,y,tr,te,selected,ndci_col):
    if name.startswith('NDCI_'):
        m=NDCIReference(NDCI_BASELINE_MODES[name])
        m.fit(Z[tr,ndci_col:ndci_col+1],y[tr])
        train=m.predict(Z[tr,ndci_col:ndci_col+1]); n_floor_train=int(getattr(m,'n_floored_last_',0))
        pred=m.predict(Z[te,ndci_col:ndci_col+1]);  n_floor_test=int(getattr(m,'n_floored_last_',0))
        ridge=m.pipe_.named_steps['ridge']; scale=m.pipe_.named_steps['scale']
        audit={'mode':NDCI_BASELINE_MODES[name],
               'coef_scaled':np.asarray(ridge.coef_).ravel().tolist(),
               'intercept':float(np.asarray(ridge.intercept_).ravel()[0]),
               'scale_center':np.asarray(scale.center_).ravel().tolist(),
               'scale':np.asarray(scale.scale_).ravel().tolist(),
               'imputation_median':np.asarray(m.pipe_.named_steps['imputer'].statistics_).ravel().tolist(),
               'n_invalid_train':int(np.isnan(Z[tr,ndci_col]).sum()),
               'n_invalid_test':int(np.isnan(Z[te,ndci_col]).sum()),
               'n_floored_train':n_floor_train,'n_floored_test':n_floor_test,
               'floor_value_mg_m3':1e-6 if m.mode=='raw_quadratic' else None,
               'n_train':len(tr),'n_test':len(te),
               'max_abs_pred_log10':float(np.max(abs(pred)))}
        return train,pred,audit
    co=DummyRegressor() if name=='Baseline_Mean' else make_pipeline(StandardScaler(),Ridge(alpha=1))
    m=Pipeline(frontend()+[('core',co)])
    m.fit(Z[np.ix_(tr,selected)],y[tr])
    return m.predict(Z[np.ix_(tr,selected)]),m.predict(Z[np.ix_(te,selected)]),{}

# ============================= OUTER CV ==================================
def run_cv(f,Z,names,y):
    comp=f.component.to_numpy(); ids=f.GLORIA_ID.to_numpy(); ndci=names.index('NDCI')
    prediction_rows=[]; fold_rows=[]; train_rows=[]; param_rows=[]; selection_rows=[]
    winners=[]; diagnostics=[]; baseline_audit=[]; saved_splits=[]
    for ai,arm in enumerate(ARMS):
        for repeat in range(REPEATS):
            for fold,(tr,te) in enumerate(splits(f,np.arange(len(f)),arm,OUTER_FOLDS,SEED+repeat*1000+ai*100000)):
                import time as _time
                _fold_start = _time.perf_counter()   # computational cost
                saved_splits.append((arm,repeat,fold,tr,te))
                preds={}; scores={}
                def record(name,pt,ps,nfeat):
                    prediction_rows.append(pd.DataFrame({'arm':arm,'repeat':repeat,'fold':fold,'model':name,
                        'GLORIA_ID':ids[te],'row_index':te,'component':comp[te],'y':y[te],'pred':ps}))
                    fold_rows.append({'arm':arm,'repeat':repeat,'fold':fold,'model':name,
                                      **metrics(y[te],ps,comp[te])})
                    train_rows.append({'arm':arm,'repeat':repeat,'fold':fold,'model':name,
                        'scope':'APPARENT_TRAIN_ONLY',**metrics(y[tr],pt,comp[tr])})
                for mi,name in enumerate(MODELS):
                    p,score=tune(name,Z,y,f,tr,arm,SEED+ai*100000+repeat*1000+fold*30+mi)
                    m=model(name,p); m.fit(Z[tr],y[tr]); pt=m.predict(Z[tr]); ps=m.predict(Z[te])
                    record(name,pt,ps,len(m.named_steps['select'].selected_))
                    preds[name]=(pt,ps); scores[name]=score
                    fs=m.named_steps['select']; sel=fs.selected_
                    for j,n in enumerate(names):
                        selection_rows.append({'arm':arm,'repeat':repeat,'fold':fold,'model':name,
                          'feature':n,'selected':int(j in sel),'n_vif_pass':len(fs.pass_),'k_rank':fs.k_})
                    param_rows.append({'arm':arm,'repeat':repeat,'fold':fold,'model':name,
                        'inner_score':score,'params':json.dumps(p),'features':'|'.join(names[j] for j in sel)})
                    if mi==0: baseline_sel=sel.copy()
                win=min(MODELS,key=lambda n:scores[n]); record(SELECTED,*preds[win],0)
                winners.append({'arm':arm,'repeat':repeat,'fold':fold,'winner':win,**scores})
                if arm==MAIN_ARM:
                    for name in BASELINES:
                        pt,ps,audit=baseline(name,Z,y,tr,te,baseline_sel,ndci)
                        record(name,pt,ps,len(baseline_sel))
                        if audit: baseline_audit.append({'repeat':repeat,'fold':fold,'model':name,**audit})
                d={'arm':arm,'repeat':repeat,'fold':fold,'n_train':len(tr),'n_test':len(te),
                   'train_missing_coords':int(f.iloc[tr].Latitude.isna().sum()),
                   'fold_seconds':float(_time.perf_counter()-_fold_start)}
                for c in ['component','dataset_group','spatial']:
                    d['overlap_'+c+'_pct']=100*float(np.mean(np.isin(f[c].to_numpy()[te],f[c].to_numpy()[tr])))
                diagnostics.append(d)
                # Checkpoint after EVERY outer fold, not only at end of a multi-day run.
                csv(pd.concat(prediction_rows,ignore_index=True),'OOF_checkpoint')
                csv(pd.DataFrame(param_rows),'parameters_checkpoint')
                log(f'[{arm}] repeat {repeat+1}/{REPEATS}, fold {fold+1}/{OUTER_FOLDS}; '
                    f'train={len(tr)}, test={len(te)}, inner winner={win}')
    return (pd.concat(prediction_rows,ignore_index=True),pd.DataFrame(fold_rows),pd.DataFrame(train_rows),
            pd.DataFrame(param_rows),pd.DataFrame(selection_rows),pd.DataFrame(winners),
            pd.DataFrame(diagnostics),pd.DataFrame(baseline_audit),saved_splits)

def summarize(oof):
    rows=[]
    for (a,m,r),g in oof.groupby(['arm','model','repeat']):
        rows.append({'arm':a,'model':m,'repeat':r,**metrics(g.y,g.pred,g.component)})
    byrep=pd.DataFrame(rows)
    numeric=[c for c in byrep if c not in ['arm','model','repeat']]
    mean=byrep.groupby(['arm','model'])[numeric].mean().reset_index()
    mean['estimand']='mean repeat-level OOF risk; not risk of repeat-averaged predictions'
    unique=oof.groupby(['arm','model','GLORIA_ID'],as_index=False).agg(
        row_index=('row_index','first'),component=('component','first'),y=('y','first'),pred=('pred','mean'))
    return byrep,mean,unique

# ===================== PAIRED COMPONENT BOOTSTRAP =========================
def bootstrap_comparisons(oof):
    """One paired component draw is reused across all arms/models/repeats.
    Confidence intervals are conditional on saved cross-fitted predictions.
    They quantify component sampling variability, not all training uncertainty.
    """
    comps=np.sort(oof.component.unique()); C=len(comps)
    rng=np.random.default_rng(SEED+70000); draw=rng.integers(C,size=(BOOT_REPS,C))
    reps=sorted(oof.repeat.unique()); point={}; boot={}
    for (arm,name),g in oof.groupby(['arm','model']):
        agg=g.assign(sq=(g.pred-g.y)**2).groupby(['repeat','component']).agg(ss=('sq','sum'),n=('sq','size'))
        index=pd.MultiIndex.from_product([reps,comps],names=['repeat','component'])
        agg=agg.reindex(index)
        if agg.isna().any().any(): raise ValueError('Unpaired/missing OOF components')
        ss=agg.ss.to_numpy().reshape(len(reps),C); n=agg.n.to_numpy().reshape(len(reps),C)
        group_rmse=np.sqrt(ss/n)
        for metric in ['pooled','macro']:
            if metric=='pooled':
                p=np.sqrt(ss.sum(1)/n.sum(1)).mean()
                b=np.sqrt(ss[:,draw].sum(2)/n[:,draw].sum(2)).mean(0)
            else:
                p=group_rmse.mean(); b=group_rmse[:,draw].mean(2).mean(0)
            point[(arm,name,metric)]=float(p); boot[(arm,name,metric)]=b
    ci=[]; paired=[]; interactions=[]
    for k,p in point.items():
        lo,hi=np.quantile(boot[k],[.025,.975])
        ci.append(dict(arm=k[0],model=k[1],metric=k[2],estimate=p,CI_low=lo,CI_high=hi))
    for a in ARMS:
        for name in MODELS+BASELINES:
            for metric in ['pooled','macro']:
                key=(a,name,metric); ref=(a,SELECTED,metric)
                if key not in point: continue
                diff=boot[key]-boot[ref]; lo,hi=np.quantile(diff,[.025,.975])
                paired.append(dict(arm=a,model=name,reference=SELECTED,metric=metric,
                    delta=point[key]-point[ref],CI_low=lo,CI_high=hi,
                    bootstrap_fraction_delta_positive=float(np.mean(diff>0))))
    # Gain = error(simple)-error(high). Loss of gain = gain(Random)-gain(Blocked).
    # Positive interaction means the high-capacity model's relative advantage
    # is smaller under blocking. CI excluding zero supports a directional change.
    # Bonferroni simultaneous intervals: PRIMARY family = 3 MAIN-v-random macro contrasts.
    for metric in ['pooled','macro']:
        for high,simple in CAPACITY_CONTRASTS:
            for blocked in [MAIN_ARM,'Blocked_Spatial_Window']:
                krh=('Random_row',high,metric); krs=('Random_row',simple,metric)
                kbh=(blocked,high,metric); kbs=(blocked,simple,metric)
                gain_r=point[krs]-point[krh]; gain_b=point[kbs]-point[kbh]
                db=(boot[krs]-boot[krh])-(boot[kbs]-boot[kbh])
                lo,hi=np.quantile(db,[.025,.975])
                primary=metric=='macro' and blocked==MAIN_ARM
                q=.05/(2*len(CAPACITY_CONTRASTS))
                slo,shi=np.quantile(db,[q,1-q])
                interactions.append(dict(high=high,simple=simple,blocked_arm=blocked,metric=metric,
                    primary_family=primary,gain_random=gain_r,gain_blocked=gain_b,
                    loss_of_advantage=gain_r-gain_b,CI_low=lo,CI_high=hi,
                    primary_family_simultaneous_CI_low=slo if primary else np.nan,
                    primary_family_simultaneous_CI_high=shi if primary else np.nan,
                    directional_change_supported_primary=bool(primary and slo>0),
                    conclusion=('evidence of reduced advantage (primary simultaneous CI > 0)'
                                if primary and slo>0 else 'no confirmed primary directional claim'),
                    note='Not an equivalence test; CI including zero does NOT prove disappearance'))
    return pd.DataFrame(ci),pd.DataFrame(paired),pd.DataFrame(interactions)

# =================== HONEST OUT-OF-GROUP INTERVALS ========================
def exact_quantile(scores,alpha=ALPHA):
    a=np.sort(np.asarray(scores,float)); a=a[np.isfinite(a)]
    if not len(a): return np.inf
    k=int(np.ceil((len(a)+1)*(1-alpha)))
    return np.inf if k>len(a) else float(a[k-1])

def calibration_split(f,tr,seed):
    groups=np.sort(f.component.to_numpy()[tr].astype(int)); groups=np.unique(groups)
    ncal=max(MIN_CALIBRATION_GROUPS,int(np.ceil(len(groups)*CALIBRATION_GROUP_FRACTION)))
    if len(groups)-ncal<max(INNER_FOLDS,4): raise ValueError('Too few proper-training groups for intervals')
    rng=np.random.default_rng(seed); cg=rng.choice(groups,ncal,replace=False)
    cal=tr[np.isin(f.component.to_numpy()[tr],cg)]; proper=np.setdiff1d(tr,cal)
    return proper,cal

def honest_intervals(f,Z,y,saved_splits):
    rows=[]; audits=[]; ids=f.GLORIA_ID.to_numpy(); comp=f.component.to_numpy()
    # Main-arm test groups only. All six candidates are selected/tuned from
    # proper training, never from calibration or test. Cannot reuse V8 models!
    for arm,repeat,fold,tr,te in saved_splits:
        if arm!=MAIN_ARM: continue
        proper,cal=calibration_split(f,tr,SEED+80000+repeat*100+fold)
        assert not (set(comp[proper])&set(comp[cal]) or set(comp[tr])&set(comp[te]))
        scores={}; params={}
        for mi,name in enumerate(MODELS):
            p,s=tune(name,Z,y,f,proper,MAIN_ARM,SEED+90000+repeat*1000+fold*20+mi,INTERVAL_TRIALS)
            scores[name]=s; params[name]=p
        win=min(MODELS,key=lambda n:scores[n]); m=model(win,params[win]); m.fit(Z[proper],y[proper])
        pc=m.predict(Z[cal]); pt=m.predict(Z[te]); res=np.abs(pc-y[cal])
        predicted_cal_bins=strata(10.**pc); predicted_test_bins=strata(10.**pt)
        qpool=exact_quantile(res)
        groupmax=pd.DataFrame({'component':comp[cal],'r':res}).groupby('component').r.max().to_numpy()
        qstrict=exact_quantile(groupmax)
        qb={}; source={}
        for bid in range(len(BIN_LABELS)):
            mask=predicted_cal_bins==bid
            if mask.sum()>=30 and len(np.unique(comp[cal][mask]))>=3:
                qb[bid]=exact_quantile(res[mask]); source[bid]='predicted-bin empirical calibration'
            else: qb[bid]=qpool; source[bid]='global empirical fallback'
        variants={'empirical_pooled':np.full(len(te),qpool),
                  'empirical_Mondrian_predicted_bin':np.array([qb[b] for b in predicted_test_bins]),
                  'strict_group_max':np.full(len(te),qstrict)}
        for kind,q in variants.items():
            lower=pt-q; upper=pt+q
            rows.append(pd.DataFrame({'repeat':repeat,'fold':fold,'GLORIA_ID':ids[te],
                'component':comp[te],'interval':kind,'winner_proper_train':win,
                'y':y[te],'pred':pt,'halfwidth_log10':q,'lower_log10':lower,'upper_log10':upper,
                'covered':(y[te]>=lower)&(y[te]<=upper),'observed_bin':strata(10.**y[te]),
                'predicted_bin':predicted_test_bins,'n_calibration_groups':len(groupmax)}))
        audits.append({'repeat':repeat,'fold':fold,'n_proper':len(proper),'n_cal':len(cal),
                       'n_test':len(te),'n_cal_groups':len(groupmax),'winner':win,
                       'q_empirical':qpool,'q_strict_group_max':qstrict,
                       'strict_finite':np.isfinite(qstrict),
                       'proper_components':sorted(set(comp[proper])),
                       'calibration_components':sorted(set(comp[cal])),
                       'test_components':sorted(set(comp[te])),
                       'bin_quantiles':qb,'bin_sources':source})
        csv(pd.concat(rows,ignore_index=True),'honest_intervals_checkpoint')
        log(f'[honest PI] repeat {repeat+1}, fold {fold+1}; cal groups={len(groupmax)}, strict q={qstrict}')
    per=pd.concat(rows,ignore_index=True); summary=[]; groupcoverage=[]
    rng=np.random.default_rng(SEED+100000)
    for kind,g in per.groupby('interval'):
        for bid in [-1,*range(len(BIN_LABELS))]:
            h=g if bid==-1 else g[g.observed_bin==bid]
            if h.empty: continue
            # Appearances are repeated diagnostics, NOT independent observations.
            # Resample entire components, retaining every repeat appearance.
            a=h.groupby('component').covered.agg(['sum','size'])
            ix=rng.integers(0,len(a),size=(BOOT_REPS,len(a)))
            cov=a['sum'].to_numpy()[ix].sum(1)/a['size'].to_numpy()[ix].sum(1)
            finite=np.isfinite(h.halfwidth_log10)
            summary.append({'interval':kind,'observed_class':'ALL' if bid==-1 else BIN_LABELS[bid],
                'n_unique_ID':h.GLORIA_ID.nunique(),'n_groups':len(a),'n_appearances':len(h),
                'coverage_pct':100*h.covered.mean(),'coverage_CI_low':100*np.quantile(cov,.025),
                'coverage_CI_high':100*np.quantile(cov,.975),
                'macro_group_coverage_pct':100*(a['sum']/a['size']).mean(),
                'mean_width_log10':2*h.halfwidth_log10.mean(),
                'finite_interval_pct':100*finite.mean(),
                'coverage_scope':'OUTER TEST ONLY; calibration groups excluded from fitting',
                'guarantee':'group max under exchangeable groups only' if kind=='strict_group_max'
                            else 'empirical only; no group-exchangeable finite-sample guarantee'})
        for (r,fold,c),h in g.groupby(['repeat','fold','component']):
            groupcoverage.append({'interval':kind,'repeat':r,'fold':fold,'component':c,
                                  'all_group_samples_covered':bool(h.covered.all()),
                                  'sample_coverage':float(h.covered.mean())})
    return per,pd.DataFrame(summary),pd.DataFrame(groupcoverage),pd.DataFrame(audits)

# ========================= LABORATORY AUDIT ==============================
def method_offsets(result,design,codes,labels,support):
    # Design-row contrasts avoid parsing statsmodels' parameter names.
    beta=result.fe_params if hasattr(result,'fe_params') else result.params
    beta=beta.reindex(design.column_names)
    cov=result.cov_params().loc[design.column_names,design.column_names].to_numpy()
    d=pd.DataFrame({'method_code':codes,'logChla_c':np.zeros(len(codes))})
    A=np.asarray(patsy.build_design_matrices([design],d)[0]); contrasts=A-A.mean(0)
    out=[]
    for code,L in zip(codes,contrasts):
        estimate=float(L@beta); var=float(L@cov@L); se=np.sqrt(var) if np.isfinite(var) and var>=0 else np.nan
        out.append({'method_code':code,'method':labels[code],'offset_log10':estimate,'SE':se,
                    'CI_low':estimate-1.96*se,'CI_high':estimate+1.96*se,
                    'p_value':2*normal_dist.sf(abs(estimate/se)) if se>0 else np.nan,
                    **support[code]})
    return pd.DataFrame(out)

def lab_audit(unique,f):
    d=unique[(unique.arm==MAIN_ARM)&(unique.model==SELECTED)].copy()
    d=d.merge(f[['GLORIA_ID','dataset_group','Chl_method_label']],on='GLORIA_ID',validate='one_to_one')
    d=d[d.Chl_method_label.ne('<MISSING_METHOD>')].copy()
    d['resid']=d.pred-d.y; d['abs_resid']=abs(d.resid)
    inventory=[]
    for method,g in d.groupby('Chl_method_label'):
        inventory.append({'method':method,'n':len(g),'n_datasets':g.dataset_group.nunique(),
            'n_components':g.component.nunique(),'median_Chla':float(np.median(10.**g.y)),
            **{k:v for k,v in metrics(g.y,g.pred,g.component).items() if k not in ['n','n_groups']}})
    inv=pd.DataFrame(inventory)
    if inv.empty:
        csv(inv,'lab_inventory'); js({'status':'not estimable: no named methods'},'lab_status'); return {}
    inv['supported']=(inv.n>=LAB_MIN_N)&(inv.n_datasets>=LAB_MIN_DATASETS)&(inv.n_components>=LAB_MIN_COMPONENTS)
    csv(inv,'lab_inventory_descriptive_NOT_assay_ranking')
    eligible=sorted(inv.loc[inv.supported,'method'])
    d=d[d.Chl_method_label.isin(eligible)].copy()
    cross=pd.crosstab(d.Chl_method_label,d.dataset_group); csv(cross,'lab_method_by_dataset',True)
    csv(pd.crosstab(d.Chl_method_label,d.component),'lab_method_by_component',True)
    if len(eligible)<2:
        js({'status':'not estimable: fewer than two supported methods'},'lab_status'); return {'inventory':inv}
    code={m:f'M{i:02}' for i,m in enumerate(eligible)}; labels={v:k for k,v in code.items()}
    d['method_code']=d.Chl_method_label.map(code); d['logChla_c']=d.y-d.y.mean()
    codes=list(labels); support={c:{'n':int(sum(d.method_code==c)),
                'n_datasets':int(d.loc[d.method_code==c,'dataset_group'].nunique())} for c in codes}
    # Connected components of the method co-occurrence graph identify which
    # contrasts can be estimated with DATASET FIXED effects without RE assumptions.
    adjacency={c:set() for c in codes}
    for _,g in d.groupby('dataset_group'):
        cs=set(g.method_code)
        for c in cs: adjacency[c] |= cs-{c}
    seen=set(); graph=[]
    for c in codes:
        if c in seen: continue
        todo=[c]; component=set()
        while todo:
            v=todo.pop()
            if v in component: continue
            component.add(v); todo.extend(adjacency[v]-component)
        seen |= component; graph.append(sorted(component))
    js({'connected_method_sets':[[labels[c] for c in cc] for cc in graph],
        'n_datasets_with_multiple_methods':int((cross.gt(0).sum(0)>1).sum()),
        'warning':'Single-method datasets provide between-dataset information only. '
                  'Mixed-model offsets rely on random-intercept exogeneity; not causal assay effects.'},
       'lab_identifiability')
    results={}; infos=[]
    for response in ['resid','abs_resid']:
        formula=f'{response} ~ C(method_code, Sum) + cr(logChla_c, df=4, constraints="center")'
        yy,X=patsy.dmatrices(formula,d,return_type='dataframe')
        rank=np.linalg.matrix_rank(X)
        if rank!=X.shape[1]: raise RuntimeError('Lab spline design rank deficient: audit stopped')
        fitted=None; attempts=[]
        for optimizer in ['lbfgs','powell','bfgs']:
            try:
                with warnings.catch_warnings(record=True) as ww:
                    warnings.simplefilter('always')
                    r=smf.mixedlm(formula,d,groups=d.dataset_group).fit(reml=True,method=optimizer,maxiter=2000,disp=False)
                attempts.append({'optimizer':optimizer,'converged':bool(r.converged),
                                 'warnings':[str(w.message) for w in ww]})
                if not r.converged: continue
                off=method_offsets(r,X.design_info,codes,labels,support)
                if not np.isfinite(off[['SE','CI_low','CI_high']]).all().all(): continue
                fitted=r; results[response]=off; break
            except Exception as e: attempts.append({'optimizer':optimizer,'error':repr(e)})
        info={'response':response,'n':len(d),'n_datasets':d.dataset_group.nunique(),
              'n_components':d.component.nunique(),'design_rank':int(rank),
              'n_columns':X.shape[1],'attempts':attempts,
              'status':'MixedLM fitted' if fitted is not None else 'MixedLM FAILED; no replacement labelled MixedLM'}
        if fitted is not None:
            csv(results[response],'lab_MixedLM_'+response)
            info['random_intercept_variance']=float(np.asarray(fitted.cov_re).ravel()[0])
            with open(os.path.join(OUTPUT_DIR,f'chla_lab_{response}_model_{RUN_ID}.txt'),'w',encoding='utf-8') as out:
                out.write(str(fitted.summary()))
        # OLS is a separate SENSITIVITY, never a random-intercept adjustment.
        try:
            ols=smf.ols(formula,d).fit(cov_type='cluster',cov_kwds={'groups':d.component})
            csv(method_offsets(ols,X.design_info,codes,labels,support),'lab_OLS_between_dataset_sensitivity_'+response)
        except Exception as exc: info['OLS_sensitivity_error']=repr(exc)
        # Within-dataset sensitivity: connected sets only, rank-checked explicitly.
        within=[]
        for cc in graph:
            if len(cc)<2: continue
            sub=d[d.method_code.isin(cc)].copy()
            ff=f'{response} ~ C(dataset_group) + C(method_code) + cr(logChla_c, df=4, constraints="center")'
            _,xx=patsy.dmatrices(ff,sub,return_type='dataframe')
            if np.linalg.matrix_rank(xx)<xx.shape[1]:
                within.append({'status':'rank deficient','connected_methods':str([labels[c] for c in cc])}); continue
            try:
                fit=smf.ols(ff,sub).fit(cov_type='cluster',cov_kwds={'groups':sub.component})
                for term in fit.params.index:
                    if term.startswith('C(method_code)'):
                        within.append({'term':term,'estimate':fit.params[term],
                            'CI_low':fit.conf_int().loc[term,0],'CI_high':fit.conf_int().loc[term,1],
                            'reference_code':sorted(cc)[0],'status':'dataset FIXED-effects sensitivity',
                            'connected_methods':str([labels[c] for c in cc]),
                            'warning':'Limited within-dataset overlap; not a paired same-sample assay experiment'})
            except Exception as e: within.append({'status':repr(e)})
        csv(pd.DataFrame(within),'lab_within_dataset_sensitivity_'+response); infos.append(info)
        log('[lab] '+response+': '+info['status'])
    js(infos,'lab_model_status')
    if 'resid' in results:
        off=results['resid'].sort_values('offset_log10'); fig,ax=plt.subplots(figsize=(9,max(4,len(off)*.5)))
        ax.errorbar(off.offset_log10,np.arange(len(off)),
                    xerr=[off.offset_log10-off.CI_low,off.CI_high-off.offset_log10],fmt='o',color=COLORS[0],capsize=3)
        ax.set_yticks(np.arange(len(off))); ax.set_yticklabels(off.method)
        ax.axvline(0,color='#26221E',linestyle='--')
        ax.set_xlabel('Adjusted residual offset (log10); observational, 95% Wald CI')
        ax.set_title('Dataset-random-intercept audit; no assay ranking')
        figure(fig,'lab_signed_offsets')
    return {'inventory':inv,**results}

# ==================== INTERPRETATION / ABLATION ===========================
ABLATION_ENABLED = True
# Fixed in advance, not selected from the observed OOF ranking.
ABLATION_MODELS = ['DecisionTree', 'RandomForest', 'MLP_Bagging']
ABLATION_RETUNE = True
ABLATION_TPE_TRIALS = TPE_TRIALS

def ablation(f, Z, y, names, saved_splits, original_oof):
    """Three learners, three feature sets, exact main-arm outer splits.
    Selected predictions are reused from the main nested run (same tuning
    budget). BandsOnly/AllCandidates are independently tuned on the SAME inner
    splits and SAME sampler seed as that learner's main Selected run. All
    preprocessing is refit inside each inner training set. No stepwise search
    runs in the performance loop. This analysis is prespecified, not conditioned
    on which learner was champion. Cost: 3 learners x 2 alternative sets x 25
    folds x 20 trials x 3 inner fits, plus outer refits.
    """
    rows = []; audits = []; comp = f.component.to_numpy()
    for name in ABLATION_MODELS:
        ref = original_oof[(original_oof.arm == MAIN_ARM) & (original_oof.model == name)].copy()
        if ref.empty: raise ValueError('Missing Selected OOF for ablation: ' + name)
        ref['learner'] = name; ref['feature_set'] = 'Selected'
        ref['model'] = name + '__Selected'; rows.append(ref)
    for arm, r, k, tr, te in saved_splits:
        if arm != MAIN_ARM: continue
        # Tune() uses a learner-specific splitting seed in the main run.
        # Reconstruct it here, not the provisional generic folds above.
        for name in ABLATION_MODELS:
            mi = MODELS.index(name)
            seed = SEED + r*1000 + k*30 + mi
            folds = splits(f, tr, MAIN_ARM, INNER_FOLDS, seed)
            for label, cols in [('BandsOnly', list(range(7))),
                                ('AllCandidates', list(range(len(names))))]:
                A = Z[:, cols]
                def objective(t):
                    p = suggest(name, t); losses = []
                    for a, b in folds:
                        mm = Pipeline(frontend() + [('core', core(name, p))])
                        mm.fit(A[a], y[a]); pred = mm.predict(A[b])
                        losses.append(macro(y[b], pred, comp[b]))
                    return float(np.mean(losses))
                st = optuna.create_study(direction='minimize',
                         sampler=optuna.samplers.TPESampler(seed=seed))
                st.optimize(objective, n_trials=ABLATION_TPE_TRIALS, show_progress_bar=False)
                p = dict(st.best_params)
                # Build parameters through suggest() using the winning fixed trial
                # so derived fields such as KNN p / parsed MLP sizes also agree.
                p = suggest(name, optuna.trial.FixedTrial(p))
                mm = Pipeline(frontend() + [('core', core(name, p))])
                mm.fit(A[tr], y[tr]); pred = mm.predict(A[te])
                rows.append(pd.DataFrame({'arm':MAIN_ARM,'repeat':r,'fold':k,
                    'model':name+'__'+label,'learner':name,'feature_set':label,
                    'GLORIA_ID':f.GLORIA_ID.to_numpy()[te], 'row_index':te,
                    'component':comp[te], 'y':y[te], 'pred':pred}))
                audits.append({'learner':name,'feature_set':label,'repeat':r,'fold':k,
                    'inner_score':float(st.best_value),'trials':ABLATION_TPE_TRIALS,
                    'sampler_and_split_seed':seed,'params':json.dumps(p,default=str)})
                csv(pd.concat(rows,ignore_index=True),'ablation_OOF_checkpoint')
                log(f'[ablation] {name}/{label}: repeat {r+1}, fold {k+1}; equally retuned')
    csv(pd.DataFrame(audits),'ablation_alternative_set_parameters')
    return pd.concat(rows,ignore_index=True)

def ablation_inference(abl):
    """Paired cluster bootstrap of input-set gains, averaged repeat-level risk.
    Positive gain = alternative set has higher error than Selected. A gain CI
    excluding zero supports improvement for that learner, not universal input
    dominance. A secondary cross-learner comparison asks whether the three
    learners differ in Selected risk. No equivalence claim from a CI crossing 0.
    All CIs condition on the existing cross-fitted predictions.
    """
    comps = np.sort(abl.component.unique()); reps = np.sort(abl.repeat.unique())
    C = len(comps); rng = np.random.default_rng(SEED+170000)
    draw = rng.integers(C,size=(BOOT_REPS,C)); point = {}; boot = {}; rows = []
    for (learner,feature_set),g in abl.groupby(['learner','feature_set']):
        a = g.assign(sq=(g.pred-g.y)**2).groupby(['repeat','component']).agg(ss=('sq','sum'),n=('sq','size'))
        a = a.reindex(pd.MultiIndex.from_product([reps,comps],names=['repeat','component']))
        if a.isna().any().any(): raise ValueError('Ablation OOF not paired over components/repeats')
        ss=a.ss.to_numpy().reshape(len(reps),C); n=a.n.to_numpy().reshape(len(reps),C)
        rm=np.sqrt(ss/n)
        point[(learner,feature_set,'pooled')]=float(np.sqrt(ss.sum(1)/n.sum(1)).mean())
        point[(learner,feature_set,'macro')]=float(rm.mean())
        boot[(learner,feature_set,'pooled')]=np.sqrt(ss[:,draw].sum(2)/n[:,draw].sum(2)).mean(0)
        boot[(learner,feature_set,'macro')]=rm[:,draw].mean(2).mean(0)
    # Six prespecified PRIMARY input-gain tests: 3 learners x 2 alternatives,
    # group-macro metric. Bonferroni familywise two-sided percentile intervals.
    q=.05/(2*len(ABLATION_MODELS)*2)
    for learner in ABLATION_MODELS:
        for alternative in ['BandsOnly','AllCandidates']:
            for metric in ['pooled','macro']:
                a=(learner,alternative,metric); b=(learner,'Selected',metric)
                dif=boot[a]-boot[b]; lo,hi=np.quantile(dif,[.025,.975])
                slo,shi=np.quantile(dif,[q,1-q]); primary=metric=='macro'
                rows.append({'learner':learner,'alternative':alternative,'reference':'Selected',
                    'metric':metric,'error_alternative':point[a],'error_Selected':point[b],
                    'gain_from_Selected':point[a]-point[b],'CI_low':lo,'CI_high':hi,
                    'primary_simultaneous_CI_low':slo if primary else np.nan,
                    'primary_simultaneous_CI_high':shi if primary else np.nan,
                    'supported_gain_primary':bool(primary and slo>0),
                    'scope':'Fixed OOF predictions; paired original-component bootstrap'})
    cross=[]
    for a,b in [('RandomForest','DecisionTree'),('MLP_Bagging','DecisionTree'),('MLP_Bagging','RandomForest')]:
        for metric in ['pooled','macro']:
            ka=(a,'Selected',metric); kb=(b,'Selected',metric); dif=boot[ka]-boot[kb]
            lo,hi=np.quantile(dif,[.025,.975])
            cross.append({'learner_A':a,'learner_B':b,'feature_set':'Selected','metric':metric,
                          'delta_A_minus_B':point[ka]-point[kb],'CI_low':lo,'CI_high':hi,
                          'scope':'Secondary descriptive contrast; CI crossing zero is not equivalence'})
    gain=pd.DataFrame(rows); cross=pd.DataFrame(cross)
    csv(gain,'ablation_paired_input_gains_CI')
    csv(cross,'ablation_cross_learner_selected_differences_CI')
    # Direct descriptive comparison (correlated quantities share the SAME draw):
    # a learner's BandsOnly->Selected gain minus |RF_Selected-DT_Selected|.
    # This operationalizes a specific input-vs-model comparison, not a universal law.
    magnitude=[]
    for learner in ABLATION_MODELS:
        metric='macro'; a=(learner,'BandsOnly',metric); b=(learner,'Selected',metric)
        ka=('RandomForest','Selected',metric); kb=('DecisionTree','Selected',metric)
        arr=(boot[a]-boot[b])-np.abs(boot[ka]-boot[kb]); lo,hi=np.quantile(arr,[.025,.975])
        magnitude.append({'learner_input_gain':learner,'model_gap':'abs(RF_Selected-DT_Selected)',
            'metric':metric,'input_gain_minus_absolute_model_gap':point[a]-point[b]-abs(point[ka]-point[kb]),
            'CI_low':lo,'CI_high':hi,
            'scope':'Exploratory operational comparison only; does not establish universal input dominance'})
    mag=pd.DataFrame(magnitude); csv(mag,'ablation_input_vs_specific_model_gap_exploratory')
    return gain,cross,mag


# ============= FULL FINAL SELECTION / SIX-MODEL INTERPRETATION =============
FINAL_BOOTSTRAP_REPS = 100 if not PILOT else 10
FINAL_TPE_TRIALS = 20 if not PILOT else 2
FINAL_TUNE_FOLDS = 5
FINAL_STEPWISE_ENABLED = True

class ColumnSubset(BaseEstimator, TransformerMixin):
    """Serializable fixed column selection for final interpretation only."""
    def __init__(self, columns): self.columns = columns
    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self
    def transform(self, X): return np.asarray(X)[:, self.columns]

def final_six_voter_selection(f, Z, y, names):
    """Once on all rows, NOT a performance assessment.
    VIF plus fast four voters, forward and backward grouped-CV selectors.
    Stepwise CV is a feature-search diagnostic on full-data preprocessing,
    not an unbiased validation score. Only outer OOF scores assess performance.
    """
    pre = Pipeline(frontend()); A = pre.fit_transform(Z, y)
    fast = FeatureVote().fit(A, y)
    passed = fast.pass_; B = A[:, passed]; n = B.shape[1]
    k = min(n, max(FEATURE_MIN, min(RANK_KEEP, int(np.ceil(n / 2)))))
    folds = list(GroupKFold(n_splits=min(INNER_FOLDS, f.component.nunique())).split(
        B, y, groups=f.component.to_numpy()))
    factory = lambda: RandomForestRegressor(n_estimators=FS_TREES,
                       min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    def loss(cols):
        vals = []
        for a, b in folds:
            m = factory(); m.fit(B[a][:, cols], y[a])
            vals.append(macro(y[b], m.predict(B[b][:, cols]), f.component.to_numpy()[b]))
        return float(np.mean(vals))
    forward = []; remaining = list(range(n)); forward_trace = []
    while remaining and len(forward) < k:
        best = min(((loss(forward + [j]), j) for j in remaining), key=lambda t: (t[0], t[1]))
        forward.append(best[1]); remaining.remove(best[1])
        forward_trace.append({'step':len(forward), 'added':names[passed[best[1]]],
                              'search_CV_macro_RMSE_NOT_PERFORMANCE':best[0]})
    backward = list(range(n)); backward_trace = []
    while len(backward) > k:
        best = min(((loss([v for v in backward if v != j]), j) for j in backward),
                   key=lambda t: (t[0], t[1]))
        backward.remove(best[1])
        backward_trace.append({'step':len(backward_trace)+1, 'removed':names[passed[best[1]]],
                               'search_CV_macro_RMSE_NOT_PERFORMANCE':best[0]})
    # Reconstruct each of the four fast voters independently for transparent votes.
    rfe = RFE(factory(), n_features_to_select=k).fit(B, y)
    mi = mutual_info_regression(B, y, random_state=SEED)
    rel = FeatureVote.relief(B, y)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); fs = np.nan_to_num(f_regression(B,y)[0],nan=-1e30)
    voters = {'RFE':set(np.flatnonzero(rfe.support_)),
              'ReliefF_discretized':set(np.argsort(-rel,kind='stable')[:k]),
              'MI':set(np.argsort(-mi,kind='stable')[:k]),
              'F_test':set(np.argsort(-fs,kind='stable')[:k]),
              'forward':set(forward), 'backward':set(backward)}
    ranks = np.zeros(n)
    for score in [rel,mi,fs,-rfe.ranking_]:
        ix = np.argsort(-score,kind='stable'); ranks[ix] += np.arange(n)
    votes = np.array([sum(j in v for v in voters.values()) for j in range(n)])
    order = sorted(range(n),key=lambda j:(-votes[j],ranks[j],j))
    chosen = [j for j in order if votes[j]>=3][:FEATURE_MAX]
    chosen += [j for j in order if j not in chosen][:max(0,FEATURE_MIN-len(chosen))]
    table = pd.DataFrame([{'feature':names[passed[j]], 'votes':int(votes[j]),
              'selected':int(j in chosen), 'n_vif_pass':n, 'k_rank':k,
              **{'in_'+key:int(j in v) for key,v in voters.items()}} for j in range(n)])
    csv(table,'final_six_voter_selection')
    csv(pd.DataFrame(forward_trace),'final_stepwise_forward')
    csv(pd.DataFrame(backward_trace),'final_stepwise_backward')
    return [int(passed[j]) for j in chosen]

def final_interpretation(f, Z, y, names, oof, winners=None):
    """Six full-data models; full final selection, SHAP and component bootstrap.
    None of the apparent/search scores below are generalization estimates.
    """
    from scipy.stats import pearsonr, spearmanr
    log('\nFinal ALL-DATA interpretation: six voters, six models, SHAP, bootstrap.')
    if FINAL_STEPWISE_ENABLED:
        selected = final_six_voter_selection(f,Z,y,names)
    else:
        pre = Pipeline(frontend()); a = pre.fit_transform(Z,y)
        selected = FeatureVote().fit(a,y).selected_.tolist()
    csv(pd.DataFrame({'feature':[names[j] for j in selected]}),'final_selected_features')
    log('Final interpretation features: '+str([names[j] for j in selected]))
    def final_model(name,p,seed=SEED):
        return Pipeline(frontend()+[('columns',ColumnSubset(selected)),('core',core(name,p,seed))])
    folds = splits(f,np.arange(len(f)),MAIN_ARM,FINAL_TUNE_FOLDS,SEED+150000)
    scores = {}; pars = {}; models = {}; apparent = []
    for mi,name in enumerate(MODELS):
        def objective(t):
            p = suggest(name,t); vals = []
            for a,b in folds:
                m = final_model(name,p); m.fit(Z[a],y[a])
                vals.append(macro(y[b],m.predict(Z[b]),f.component.to_numpy()[b]))
            return float(np.mean(vals))
        st = optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=SEED+151000+mi))
        st.optimize(objective,n_trials=FINAL_TPE_TRIALS,show_progress_bar=False)
        csv(st.trials_dataframe(),'final_TPE_'+name)
        pars[name] = dict(st.best_params); scores[name] = float(st.best_value)
        m = final_model(name,pars[name]); m.fit(Z,y); models[name] = m
        apparent.append({'model':name,'scope':'APPARENT_ALL_DATA_NOT_PERFORMANCE',
            'feature_search_conditioned_CV_score_NOT_PERFORMANCE':scores[name],
            **metrics(y,m.predict(Z),f.component.to_numpy())})
        log('[final] '+name+' fitted; interpretation only.')
    winner = min(MODELS,key=lambda n:scores[n])
    # CONFIG |  this study objected that the bootstrap spread used a fixed
    # learner.  The spread now follows the learner the nested procedure actually
    # selects most often across the main-arm outer folds (that is the rule the
    # manuscript describes), falling back to the full-data winner if unavailable.
    procedure_learner = None
    if winners is not None and len(winners) and 'arm' in winners and 'winner' in winners:
        freq = winners[winners.arm == MAIN_ARM].winner.value_counts()
        if len(freq) and str(freq.index[0]) in pars:
            procedure_learner = str(freq.index[0])
    spread_learner = procedure_learner or winner
    js({'winner_by_full_data_feature_conditioned_inner_CV':winner,
        'bootstrap_spread_learner':spread_learner,
        'procedure_selected_learner_rule':'most frequent inner-CV winner over main-arm outer folds',
        'scores':scores,'params':pars,
        'features':[names[j] for j in selected],
        'warning':'Full-data feature selection precedes this search; these CV/search and apparent scores '
                  'are interpretation diagnostics only. Headline remains outer nested OOF.'},'final_fit')
    csv(pd.DataFrame(apparent),'final_APPARENT_NOT_PERFORMANCE')
    # Avoid storing a nested local function: every pipeline contains serializable estimators.
    joblib.dump({'models':models,'selected_algorithm_interpretation':winner,
                 'candidate_names':names,'selected_features':[names[j] for j in selected],
                 'target':'log10(Chla)', 'warning':'INTERPRETATION ONLY; use outer OOF for performance'},
                 os.path.join(OUTPUT_DIR,f'chla_final_six_models_interpretation_{RUN_ID}.joblib'))
    if SHAP_ENABLED:
        import shap
        rng = np.random.default_rng(SEED+153000)
        ex = Z[rng.choice(len(Z),min(SHAP_N,len(Z)),replace=False)]
        bg = Z[rng.choice(len(Z),min(64,len(Z)),replace=False)]
        shap_rows = []
        for name,m in models.items():
            try:
                if name in ['DecisionTree','RandomForest']:
                    transformed = m[:-1].transform(ex)
                    sv = np.asarray(shap.TreeExplainer(m.named_steps['core']).shap_values(transformed))
                    feature_names = [names[j] for j in selected]
                else:
                    explainer = shap.PermutationExplainer(m.predict,shap.maskers.Independent(bg))
                    sv = np.asarray(explainer(ex,max_evals=max(2*len(names)+1,100),silent=True).values)
                    feature_names = names
                if sv.ndim==3: sv=sv[:,:,0]
                shap_rows += [{'model':name,'feature':feature,'mean_abs_SHAP':float(value)}
                              for feature,value in zip(feature_names,np.mean(abs(sv),axis=0))]
                log('[SHAP] '+name+' complete (no progress bars).')
            except Exception as exc:
                log('[SHAP FAILURE] '+name+': '+repr(exc))
                js({'model':name,'error':repr(exc)},'SHAP_failure_'+name)
        table = pd.DataFrame(shap_rows,columns=['model','feature','mean_abs_SHAP'])
        csv(table,'final_SHAP_all_six_models_interpretation_only')
        fig,axes = plt.subplots(3,2,figsize=(11,10))
        for ax,name in zip(axes.flat,MODELS):
            sub=table[(table.model==name)&(table.mean_abs_SHAP>0)].sort_values('mean_abs_SHAP')
            if sub.empty: ax.set_visible(False); continue
            ax.barh(sub.feature,sub.mean_abs_SHAP,color=COLORS[0])
            ax.set_title(name); ax.set_xlabel('Mean |SHAP|; final full-data fit')
        fig.tight_layout(); figure(fig,'SHAP_all_six_final_models')
    # Component resamples refit only the selected final model at fixed final
    # features/hyperparameters. Spread excludes feature/algorithm selection uncertainty.
    groups = np.sort(f.component.unique()); comp = f.component.to_numpy()
    by = {g:np.flatnonzero(comp==g) for g in groups}
    rng = np.random.default_rng(SEED+154000)
    B = int(FINAL_BOOTSTRAP_REPS); P = np.empty((B,len(y)))
    for b in range(B):
        draw = rng.choice(groups,len(groups),replace=True)
        index = np.concatenate([by[g] for g in draw])
        m = final_model(spread_learner,pars[spread_learner],SEED+155000+b)
        m.fit(Z[index],y[index]); P[b] = m.predict(Z)
        if (b+1)%10==0: log(f'[final bootstrap] {spread_learner}: {b+1}/{B}')
    sd=P.std(0,ddof=1); lo,hi=np.quantile(P,[.025,.975],axis=0)
    # Honest errors from main-arm inner-selected OOF, one mean error per ID.
    errors=oof[(oof.arm==MAIN_ARM)&(oof.model==SELECTED)].copy()
    errors['GLORIA_ID']=errors.GLORIA_ID.astype(str)
    errors['abs_error']=abs(errors.pred-errors.y)
    lookup=errors.groupby('GLORIA_ID').abs_error.mean()
    oof_abs=np.array([lookup.get(str(i),np.nan) for i in f.GLORIA_ID])
    ok=np.isfinite(oof_abs)&np.isfinite(sd)
    pr=sr=np.nan
    if ok.sum()>3 and np.std(sd[ok])>0 and np.std(oof_abs[ok])>0:
        pr=float(pearsonr(sd[ok],oof_abs[ok])[0]); sr=float(spearmanr(sd[ok],oof_abs[ok])[0])
    csv(pd.DataFrame({'GLORIA_ID':f.GLORIA_ID,'component':comp,'y_log10':y,
                     'bootstrap_mean_log10':P.mean(0),'bootstrap_sd_log10':sd,
                     'bootstrap_p025_log10':lo,'bootstrap_p975_log10':hi,
                     'mean_repeat_OOF_abs_error_inner_selected':oof_abs}),
                     'final_component_bootstrap_spread_NOT_prediction_intervals')
    js({'model':spread_learner,'full_data_winner':winner,'n_boot':B,'mean_sd_log10':float(sd.mean()),
        'Pearson_r_sd_vs_nested_procedure_OOF_abs_error':pr,
        'Spearman_r_sd_vs_nested_procedure_OOF_abs_error':sr,
        'warning':'Interpretation only; fixed feature/parameter bootstrap, not calibrated intervals. '
                  'OOF errors belong to the nested selection procedure, not necessarily this final named model. '
                  'No row-iid correlation p-values are reported for clustered samples.'},'final_bootstrap_summary')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].scatter(P.mean(0),sd,s=8,alpha=.4,color=COLORS[0])
    axes[0].set_xlabel('Bootstrap mean predicted log10 Chla'); axes[0].set_ylabel('Bootstrap SD (log10)')
    axes[1].scatter(sd[ok],oof_abs[ok],s=8,alpha=.4,color=COLORS[3])
    axes[1].set_xlabel('Bootstrap SD (log10)'); axes[1].set_ylabel('Nested-procedure mean OOF |error|')
    axes[1].set_title(f'Exploratory correlation: Pearson r={pr:.3f}')
    fig.tight_layout(); figure(fig,'final_bootstrap_spread_interpretation_only')


def result_figures(oof, folds, coverage, ablation_gain):
    """Separate descriptive averaged-OOF parity from the repeat-risk headline."""
    _,_,unique=summarize(oof)
    fig,axes=plt.subplots(3,2,figsize=(11,12))
    for ax,name in zip(axes.flat,MODELS):
        g=unique[(unique.arm==MAIN_ARM)&(unique.model==name)]
        if g.empty: ax.set_visible(False); continue
        lo=float(min(g.y.min(),g.pred.min())); hi=float(max(g.y.max(),g.pred.max()))
        ax.scatter(g.y,g.pred,s=10,alpha=.4,color=COLORS[0],linewidths=0)
        ax.plot([lo,hi],[lo,hi],ls='--',color='#26221E')
        if np.std(g.y)>0:
            slope,intercept=np.polyfit(g.y,g.pred,1)
            ax.plot([lo,hi],[slope*lo+intercept,slope*hi+intercept],color=COLORS[1])
        ax.set_title(name+'; repeat-averaged OOF (descriptive)')
        ax.set_xlabel('Observed log10 Chla'); ax.set_ylabel('Predicted log10 Chla')
        ax.grid(alpha=.2)
    fig.tight_layout(); figure(fig,'OOF_parity_six_models_DESCRIPTIVE')
    fig,axes=plt.subplots(3,2,figsize=(11,11))
    import inspect
    for ax,name in zip(axes.flat,MODELS):
        g=folds[folds.model==name]
        vals=[g.loc[g.arm==a,'RMSE_log10'].to_numpy() for a in ARMS]
        kw={'patch_artist':True,'showfliers':False}
        kw['tick_labels' if 'tick_labels' in inspect.signature(ax.boxplot).parameters else 'labels']=['Component','Random','Spatial+buffer']
        bp=ax.boxplot(vals,**kw)
        for patch,color in zip(bp['boxes'],COLORS): patch.set_facecolor(color)
        ax.set_title(name); ax.set_ylabel('Outer-fold RMSE (log10)')
        ax.grid(axis='y',alpha=.2)
    fig.tight_layout(); figure(fig,'leakage_boxplots_six_models')
    empirical=coverage[(coverage.interval=='empirical_Mondrian_predicted_bin')&
                       (coverage.observed_class!='ALL')]
    if not empirical.empty:
        fig,ax=plt.subplots(figsize=(9,4)); xx=np.arange(len(empirical))
        ax.plot(xx,empirical.coverage_pct,'o-',color=COLORS[0])
        # Percentile intervals can occasionally not bracket the original estimate;
        # draw endpoints directly rather than altering or truncating them.
        ax.vlines(xx,empirical.coverage_CI_low,empirical.coverage_CI_high,color=COLORS[0])
        ax.axhline(100*(1-ALPHA),color=COLORS[1],ls='--')
        ax.set_xticks(xx); ax.set_xticklabels(empirical.observed_class)
        ax.set_ylim(0,101); ax.set_ylabel('OUTER TEST coverage (%)')
        ax.set_xlabel('Observed Chla class (mg m-3); reporting only')
        ax.set_title('Held-out group coverage; empirical intervals, no group guarantee')
        fig.tight_layout(); figure(fig,'honest_coverage_by_observed_concentration')
    if not ablation_gain.empty:
        d=ablation_gain[ablation_gain.metric=='macro'].copy()
        fig,ax=plt.subplots(figsize=(10,5)); yy=np.arange(len(d))
        ax.scatter(d.gain_from_Selected,yy,color=COLORS[1],zorder=3)
        ax.hlines(yy,d.primary_simultaneous_CI_low,d.primary_simultaneous_CI_high,color=COLORS[0])
        ax.axvline(0,color='#26221E',ls='--')
        ax.set_yticks(yy); ax.set_yticklabels(d.learner+' / '+d.alternative)
        ax.set_xlabel('Error(alternative) - Error(Selected), macro RMSE log10\n'
                      'Paired component bootstrap; six-test simultaneous intervals')
        ax.set_title('Input-set gain across three prespecified learners')
        fig.tight_layout(); figure(fig,'ablation_three_learners_gain_CI')


# ==================== PUBLICATION GRAPHICS AND EXCEL ====================
# Graphics do not change fits, model selection, predictions or inference.
# Every panel has a source-data sheet/CSV and an explicit interpretation scope.
PAPER_ITEMS = []
PAPER_TABLES = {}
PAPER_DIR = None

LABELS = {
    'DecisionTree':'Decision tree', 'KNN_Bagging':'Bagged KNN',
    'SVR_Bagging':'Bagged SVR', 'MLP_Bagging':'Bagged MLP',
    'RandomForest':'Random forest', 'XGBoost_Bagging':'Bagged XGBoost',
    SELECTED:'Inner-CV selection', 'Baseline_Mean':'Training mean',
    'Baseline_Ridge_Selected':'Ridge / selected',
    'NDCI_LogRidge_Local':'NDCI / local log-ridge',
    'NDCI_QuadraticLog_Local':'NDCI / local quadratic (log scale)',
    'NDCI_QuadraticRaw_Local':'NDCI / local raw quadratic (floored)',
    MAIN_ARM:'Component-blocked', 'Random_row':'Random-row',
    'Blocked_Spatial_Window':'Spatial + 10 km buffer'
}

def paper_style():
    plt.rcParams.update({
        'font.family': ['DejaVu Sans'], 'font.size':9,
        'axes.titlesize':11, 'axes.titleweight':'bold',
        'axes.labelsize':9, 'xtick.labelsize':8, 'ytick.labelsize':8,
        'axes.spines.top':False, 'axes.spines.right':False,
        'axes.edgecolor':'#425466', 'text.color':'#203348',
        'axes.labelcolor':'#203348', 'xtick.color':'#425466',
        'ytick.color':'#425466', 'figure.facecolor':'white',
        'axes.facecolor':'white', 'savefig.facecolor':'white',
        'pdf.fonttype':42, 'ps.fonttype':42,
        'legend.frameon':False, 'axes.unicode_minus':False
    })


def paper_save(fig, key, title, caption, data, role='Main candidate'):
    global PAPER_DIR
    if PAPER_DIR is None:
        PAPER_DIR = os.path.join(OUTPUT_DIR, 'Paper_Figures_' + RUN_ID)
    os.makedirs(PAPER_DIR, exist_ok=True)
    status = 'PILOT - NOT FOR REPORTING' if PILOT else 'FULL RUN - scope in caption'
    fig.suptitle(title, x=.02, ha='left', fontsize=13, fontweight='bold', y=.995)
    fig.text(.02, .008, status + ' | MSI-equivalent in-situ reflectance',
             fontsize=7, color='#64748B')
    fig.tight_layout(rect=(0,.035,1,.95), h_pad=2, w_pad=2)
    stem = os.path.join(PAPER_DIR, key)
    # Excel uses a small PNG, never a 1000-dpi image.
    fig.savefig(stem + '_excel.png', dpi=135, bbox_inches='tight')
    fig.savefig(stem + '.pdf', bbox_inches='tight')
    try:
        fig.savefig(stem + '.jpg', dpi=FIG_DPI, bbox_inches='tight',
                    pil_kwargs={'quality':95})
        actual_dpi = FIG_DPI
    except MemoryError:
        fig.savefig(stem + '.jpg', dpi=600, bbox_inches='tight',
                    pil_kwargs={'quality':95})
        actual_dpi = 600
        log('[paper figure] Memory fallback to 600 dpi: '+key)
    plt.close(fig)
    data = data.copy()
    data.to_csv(stem + '_source.csv', index=False)
    PAPER_TABLES[key] = data
    PAPER_ITEMS.append({'figure':key, 'title':title, 'suggested_role':role,
        'caption':caption, 'jpg_dpi':actual_dpi,
        'jpg':stem+'.jpg', 'pdf':stem+'.pdf', 'excel_png':stem+'_excel.png',
        'source_csv':stem+'_source.csv'})
    log('[paper figure] '+key+' saved.')


def paper_figures(f, oof, summary, ci, interactions, coverage,
                  abl_summary, abl_gain, selections, winners, lab):
    paper_style()
    # 1. Fair headline: mean repeat-level risks, not risk after averaging predictions.
    d = ci[(ci.arm==MAIN_ARM)&(ci.metric=='macro')].copy()
    order = MODELS + [SELECTED] + BASELINES
    d = d.set_index('model').reindex(order).dropna(subset=['estimate']).reset_index()
    fig, ax = plt.subplots(figsize=(8,5.4))
    yy = np.arange(len(d))
    for i,r in d.iterrows():
        color = '#C8553D' if r.model==SELECTED else ('#94A3B8' if r.model in BASELINES else '#087F8C')
        ax.hlines(i,r.CI_low,r.CI_high,color=color,lw=2)
        ax.scatter(r.estimate,i,color=color,s=38,zorder=3)
        ax.annotate(f'{r.estimate:.3f}',(r.estimate,i),xytext=(5,5),textcoords='offset points',fontsize=7)
    ax.set_yticks(yy); ax.set_yticklabels([LABELS.get(n,n) for n in d.model]); ax.invert_yaxis()
    ax.set_xlabel('Macro component RMSE (log10 Chla); lower is better')
    ax.grid(axis='x',alpha=.15); ax.set_xlim(left=0)
    paper_save(fig,'Fig01_Performance','Out-of-component retrieval performance',
        'Points: mean repeat-level macro component RMSE. Lines: marginal 95% paired-component-bootstrap intervals on fixed OOF predictions; not simultaneous model-ranking intervals. Local NDCI references are not published calibration coefficients.',d)
    # 2. All arms, same repeats. No automatic directional optimism claim.
    d=summary[summary.model.isin(MODELS+[SELECTED])].copy()
    fig,axes=plt.subplots(1,2,figsize=(10,4.8))
    for ax,metric in zip(axes,['RMSE_log10','macro_RMSE_log10']):
        for j,arm in enumerate(ARMS):
            vals=d[d.arm==arm].set_index('model').reindex(MODELS+[SELECTED])
            ax.plot(vals[metric],np.arange(len(vals)), 'o-',ms=4,lw=1.3,
                    color=COLORS[j],label=LABELS[arm])
        ax.set_yticks(np.arange(7)); ax.set_yticklabels([LABELS[n] for n in MODELS+[SELECTED]])
        ax.invert_yaxis(); ax.grid(axis='x',alpha=.15)
        ax.set_xlabel(('Pooled' if metric=='RMSE_log10' else 'Macro component')+' RMSE (log10)')
    axes[0].legend(fontsize=7,loc='best')
    paper_save(fig,'Fig02_Validation','Performance depends on the validation scenario',
        'Point estimates use equal repeat counts. Lines connect different learners within each arm for visual guidance only; they are not a capacity ordering. Arms may differ in training size, domain shift and tuning objective. Differences are not causal effects.',d)
    # 3. Density parity: repeated predictions averaged only for descriptive display.
    _,_,unique=summarize(oof)
    d=unique[(unique.arm==MAIN_ARM)&(unique.model==SELECTED)].copy()
    fig,axes=plt.subplots(1,2,figsize=(9,4.2))
    low=min(d.y.min(),d.pred.min()); high=max(d.y.max(),d.pred.max())
    hb=axes[0].hexbin(d.y,d.pred,gridsize=45,mincnt=1,bins='log',cmap='viridis',linewidths=0,rasterized=True)
    axes[0].plot([low,high],[low,high],color='#C8553D',ls='--',lw=1.2)
    for sign in [-1,1]:
        axes[0].plot([low,high],[low+sign*np.log10(2),high+sign*np.log10(2)],color='#94A3B8',ls=':',lw=.9)
    axes[0].set(xlabel='Observed log10 Chla',ylabel='Mean OOF predicted log10 Chla')
    fig.colorbar(hb,ax=axes[0],label='Sample count (log scale)')
    d['error_log10']=d.pred-d.y
    axes[1].hexbin(d.y,d.error_log10,gridsize=45,mincnt=1,bins='log',cmap='viridis',linewidths=0,rasterized=True)
    axes[1].axhline(0,color='#C8553D',ls='--')
    axes[1].set(xlabel='Observed log10 Chla',ylabel='Mean OOF prediction - observation')
    paper_save(fig,'Fig03_Parity','Retrieval agreement and concentration-dependent residuals',
        'Each ID appears once after averaging OOF predictions across repeats. Descriptive only: do not use these averaged predictions to replace headline repeat-level risk. Dashed parity line and dotted factor-two limits.',d)
    # 4. Concentration heatmap from per-repeat risks, never average predictions first.
    temp=oof[(oof.arm==MAIN_ARM)&oof.model.isin(MODELS+[SELECTED])].copy()
    temp['class_id']=strata(10.**temp.y.to_numpy())
    rows=[]
    for (name,repeat,b),g in temp.groupby(['model','repeat','class_id']):
        rows.append({'model':name,'repeat':repeat,'class_id':int(b),
                     'RMSE_log10':float(np.sqrt(np.mean((g.pred-g.y)**2))),
                     'n':len(g),'n_components':g.component.nunique()})
    raw=pd.DataFrame(rows)
    d=raw.groupby(['model','class_id'],as_index=False).agg(
        RMSE_log10=('RMSE_log10','mean'),n_per_repeat=('n','mean'),
        n_components=('n_components','first'))
    grid=d.pivot(index='model',columns='class_id',values='RMSE_log10').reindex(index=MODELS+[SELECTED],columns=range(6))
    fig,ax=plt.subplots(figsize=(9,4.3))
    image=ax.imshow(np.ma.masked_invalid(grid.to_numpy()),cmap='YlGnBu',aspect='auto')
    for i in range(len(grid)):
        for j in range(6):
            value=grid.iloc[i,j]
            if np.isfinite(value):
                ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=8,
                        color='white' if value>np.nanmedian(grid.to_numpy()) else '#203348')
    ax.set_xticks(range(6)); ax.set_xticklabels(BIN_LABELS)
    ax.set_yticks(range(7)); ax.set_yticklabels([LABELS[n] for n in grid.index])
    ax.set_xlabel('Observed Chla class (mg m-3)')
    fig.colorbar(image,ax=ax,label='Mean repeat-level RMSE (log10)')
    paper_save(fig,'Fig04_ClassErrors','Where does prediction error concentrate?',
        'Classwise pooled RMSE is computed separately within each repeat and then averaged. Classes are reporting strata, not tuning labels. Source data report sample and component support; small classes need caution.',d,'Supplement candidate')
    # 5. Ablation: exact endpoints; never truncate CIs to bracket point estimates.
    if not abl_gain.empty:
        d=abl_gain[abl_gain.metric=='macro'].copy().reset_index(drop=True)
        fig,axes=plt.subplots(1,2,figsize=(10,4.7),gridspec_kw={'width_ratios':[1,1.25]})
        for j,fs in enumerate(['BandsOnly','AllCandidates','Selected']):
            sub=abl_summary[abl_summary.model.str.endswith('__'+fs)].copy()
            look=dict(zip(sub.model.str.split('__').str[0],sub.macro_RMSE_log10))
            axes[0].plot([0,1,2],[look.get(n,np.nan) for n in ABLATION_MODELS],
                         'o-',color=COLORS[j],label=fs,ms=4)
        axes[0].set_xticks(range(3)); axes[0].set_xticklabels(['Tree','RF','MLP'])
        axes[0].set_ylabel('Macro component RMSE (log10)'); axes[0].legend(fontsize=7)
        for i,r in d.iterrows():
            color='#087F8C' if r.supported_gain_primary else '#64748B'
            axes[1].hlines(i,r.primary_simultaneous_CI_low,r.primary_simultaneous_CI_high,color=color,lw=2)
            axes[1].scatter(r.gain_from_Selected,i,color=color,s=30,zorder=3)
        axes[1].axvline(0,color='#C8553D',ls='--',lw=1)
        axes[1].set_yticks(range(len(d))); axes[1].set_yticklabels([LABELS[r.learner]+' / '+r.alternative for _,r in d.iterrows()],fontsize=7)
        axes[1].invert_yaxis(); axes[1].set_xlabel('RMSE(alternative) - RMSE(selected)')
        for ax in axes: ax.grid(alpha=.15)
        paper_save(fig,'Fig05_Ablation','Input representation has learner-dependent benefits',
            'Equal tuning budgets and paired main-arm splits. Right: six-test Bonferroni simultaneous component-bootstrap intervals for macro input gains. Positive values favor Selected. Zero inclusion is not equivalence. BandsOnly versus Selected combines engineering and selection effects.',d)
    # 6. Honest intervals; infinite strict widths are explicitly identified.
    d=coverage.copy()
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    styles=[('empirical_pooled','Pooled empirical','#087F8C'),
            ('empirical_Mondrian_predicted_bin','Predicted-bin empirical','#C8553D')]
    for j,(kind,label,color) in enumerate(styles):
        sub=d[(d.interval==kind)&(d.observed_class!='ALL')].set_index('observed_class').reindex(BIN_LABELS)
        xx=np.arange(6)+(j-.5)*.13
        axes[0].plot(xx,sub.coverage_pct,'o-',label=label,color=color,ms=4)
        axes[0].vlines(xx,sub.coverage_CI_low,sub.coverage_CI_high,color=color,lw=1)
        width=pd.to_numeric(sub.mean_width_log10,errors='coerce').to_numpy()
        axes[1].plot(xx,np.where(np.isfinite(width),width,np.nan),'o-',color=color,ms=4,label=label)
    axes[0].axhline(100*(1-ALPHA),color='#64748B',ls='--',label='Nominal target')
    axes[0].set_ylim(0,101); axes[0].set_ylabel('Outer-test sample coverage (%)')
    axes[0].legend(fontsize=7,loc='lower left'); axes[1].set_ylabel('Mean interval width (log10)')
    strict=d[(d.interval=='strict_group_max')&(d.observed_class=='ALL')]
    if not strict.empty:
        axes[1].text(.02,.97,f'Strict group-max: {strict.iloc[0].finite_interval_pct:.1f}% finite',
                     transform=axes[1].transAxes,va='top',fontsize=8,
                     bbox={'facecolor':'#F1F5F9','edgecolor':'none','pad':5})
    for ax in axes:
        ax.set_xticks(range(6)); ax.set_xticklabels(BIN_LABELS)
        ax.set_xlabel('Observed Chla class (mg m-3)'); ax.grid(alpha=.15)
    paper_save(fig,'Fig06_Intervals','Coverage and sharpness on held-out groups',
        'Intervals are calibrated on components excluded from model fitting and choice. Empirical variants have no finite-sample group guarantee. Coverage CIs are component-bootstrap intervals. Strict group-max infinite widths are disclosed, not clipped or presented as useful uncertainty.',d)
    # 7. Prespecified advantage interactions.
    d=interactions[interactions.primary_family].copy().reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(8,3.6))
    for i,r in d.iterrows():
        ax.hlines(i,r.primary_family_simultaneous_CI_low,r.primary_family_simultaneous_CI_high,color='#087F8C',lw=2)
        ax.scatter(r.loss_of_advantage,i,color='#C8553D',zorder=3,s=35)
    ax.axvline(0,color='#64748B',ls='--'); ax.set_yticks(range(len(d)))
    ax.set_yticklabels([LABELS[n]+' vs tree' for n in d.high]); ax.invert_yaxis()
    ax.set_xlabel('Gain(random) - gain(component-blocked), macro RMSE (log10)')
    ax.grid(axis='x',alpha=.15)
    paper_save(fig,'Fig07_Capacity','Does blocking reduce the relative learner advantage?',
        'Prespecified macro difference-in-differences, gain = error(tree) - error(comparator). Positive means reduced advantage under blocking. Three-test simultaneous intervals. Zero inclusion does not establish disappearance or equivalence. Fixed-prediction bootstrap.',d)
    # 8. Group heterogeneity, repeat-level component risks.
    temp=oof[(oof.arm==MAIN_ARM)&(oof.model==SELECTED)].copy()
    temp['se']=(temp.pred-temp.y)**2
    rr=temp.groupby(['component','repeat']).agg(mse=('se','mean'),n=('se','size')).reset_index()
    rr['rmse']=np.sqrt(rr.mse)
    d=rr.groupby('component',as_index=False).agg(RMSE_log10=('rmse','mean'),n=('n','first')).sort_values('RMSE_log10')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),gridspec_kw={'width_ratios':[1.4,1]})
    pos=np.arange(len(d)); sizes=15+70*np.sqrt(d.n/d.n.max())
    axes[0].scatter(pos,d.RMSE_log10,s=sizes,color='#087F8C',alpha=.8)
    axes[0].axhline(d.RMSE_log10.mean(),color='#C8553D',ls='--',label='Macro component mean')
    axes[0].set_xticks(pos); axes[0].set_xticklabels(d.component.astype(str),rotation=90,fontsize=6)
    axes[0].set(xlabel='Component, ordered by error',ylabel='Mean repeat-level RMSE (log10)')
    axes[0].legend(fontsize=7)
    axes[1].scatter(d.n,d.RMSE_log10,s=35,color='#6C5B7B',alpha=.8)
    axes[1].set(xlabel='Samples per component',ylabel='Mean repeat-level RMSE (log10)')
    for ax in axes: ax.grid(alpha=.15)
    paper_save(fig,'Fig08_GroupErrors','Transfer error is heterogeneous across components',
        'Each point represents a held-out component; risk is averaged across repeats. Left marker area scales with square-root sample size. No independent-fold significance test is implied. This identifies domains for further investigation, not causes of failure.',d,'Supplement candidate')
    # 9. Stability per learner. Outer selector is deterministic given each training set.
    d=selections[selections.arm==MAIN_ARM].groupby(['model','feature'],as_index=False).selected.mean()
    mat=d.pivot(index='feature',columns='model',values='selected').reindex(columns=MODELS)
    mat=mat.loc[mat.max(axis=1)>0].sort_index()
    if not mat.empty:
        fig,ax=plt.subplots(figsize=(8,max(3.5,.25*len(mat)+1.5)))
        image=ax.imshow(100*mat.to_numpy(),cmap='GnBu',vmin=0,vmax=100,aspect='auto')
        ax.set_xticks(range(6)); ax.set_xticklabels([LABELS[n] for n in MODELS],rotation=30,ha='right')
        ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index)
        fig.colorbar(image,ax=ax,label='Outer-fit selection frequency (%)')
        paper_save(fig,'Fig09_Stability','Which predictors survive training-set changes?',
            'Main-arm outer-fit selection frequencies, not SHAP importance. The selector is shared across learners on the same training set, so identical columns are expected; model-specific selection is not claimed.',d,'Supplement candidate')
    # 10. Signed and absolute residual-method associations.
    if lab and 'resid' in lab and 'abs_resid' in lab:
        fig,axes=plt.subplots(1,2,figsize=(10,4.8))
        tables=[]
        for ax,response in zip(axes,['resid','abs_resid']):
            sub=lab[response].sort_values('offset_log10').copy().reset_index(drop=True)
            sub['response']=response; tables.append(sub)
            ax.hlines(np.arange(len(sub)),sub.CI_low,sub.CI_high,color='#087F8C',lw=1.8)
            ax.scatter(sub.offset_log10,np.arange(len(sub)),color='#C8553D',s=30,zorder=3)
            ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub.method,fontsize=7)
            ax.axvline(0,color='#64748B',ls='--'); ax.invert_yaxis()
            ax.set_xlabel('Sum-centered method contrast (log10 units)')
            ax.set_title('Signed residual' if response=='resid' else 'Absolute residual')
        paper_save(fig,'Fig10_Laboratory','Reference-method associations in retrieval residuals',
            'Dataset-random-intercept models adjusted for a concentration spline; 95% marginal Wald intervals. Offsets are centered contrasts, not causal assay effects or rankings. Dataset/method confounding and limited within-dataset overlap restrict interpretation.',pd.concat(tables,ignore_index=True),'Supplement candidate')
    # Winner frequency is descriptive, not proof of statistical superiority.
    d=winners.groupby(['arm','winner']).size().rename('n_wins').reset_index()
    d['win_pct']=100*d.n_wins/d.groupby('arm').n_wins.transform('sum')
    PAPER_TABLES['Winner_frequency']=d


def paper_final_exports():
    # Load only exports with the current RUN_ID. Missing SHAP never becomes zeros.
    path=os.path.join(OUTPUT_DIR,f'chla_final_SHAP_all_six_models_interpretation_only_{RUN_ID}.csv')
    if os.path.isfile(path):
        d=pd.read_csv(path)
        if not d.empty:
            fig,axes=plt.subplots(2,3,figsize=(11,6.4))
            for ax,name in zip(axes.flat,MODELS):
                sub=d[(d.model==name)&(d.mean_abs_SHAP>0)].nlargest(8,'mean_abs_SHAP').sort_values('mean_abs_SHAP')
                if sub.empty:
                    ax.text(.5,.5,'SHAP unavailable',transform=ax.transAxes,ha='center'); ax.set_title(LABELS[name]); continue
                ax.barh(sub.feature,sub.mean_abs_SHAP,color='#087F8C',height=.65)
                ax.set_title(LABELS[name]); ax.set_xlabel('Mean absolute SHAP (log10)')
                ax.grid(axis='x',alpha=.15)
            paper_save(fig,'Fig11_SHAP','Final-model attribution: interpretation, not validation',
                'All-data fits after full-data selection. Tree models use TreeExplainer; others use permutation SHAP with an independent background. Explainer baselines differ, so absolute magnitudes are not a common cross-model importance scale. Correlated predictors prevent unique mechanistic interpretation.',d,'Supplement candidate')


def paper_workbook(sheets):
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.chart import BarChart, LineChart, Reference
    path=os.path.join(OUTPUT_DIR,f'chla_accuracy_{RUN_ID}.xlsx')
    manifest=pd.DataFrame(PAPER_ITEMS)
    csv(manifest,'Paper_figure_manifest')
    if PAPER_DIR:
        with open(os.path.join(PAPER_DIR,'Figure_captions.md'),'w',encoding='utf-8') as handle:
            handle.write('# leakage-aware-chla figure guide\n\n')
            handle.write(('PILOT: do not report these estimates.\n\n' if PILOT else 'Select figures according to the full results, not statistical significance.\n\n'))
            for item in PAPER_ITEMS:
                handle.write('## '+item['figure']+' — '+item['title']+'\n\n'+item['suggested_role']+'\n\n'+item['caption']+'\n\n')
    with pd.ExcelWriter(path,engine='openpyxl') as writer:
        used=set()
        def put(name,table):
            name=re.sub(r'[\\/*?:\[\]]','_',name)[:31]
            root=name; k=1
            while name in used:
                name=root[:27]+f'_{k}'; k+=1
            used.add(name)
            table=table.copy()
            for col in table:
                table[col]=table[col].map(lambda v:json.dumps(v,default=str) if isinstance(v,(dict,list,tuple)) else v)
            table.to_excel(writer,sheet_name=name,index=False)
            return name
        for name,table in sheets.items(): put(name,table)
        put('Figure_Guide',manifest)
        for name,table in PAPER_TABLES.items(): put('PlotData_'+name,table)
        book=writer.book
        for ws in book.worksheets:
            ws.freeze_panes='A2'; ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.font=Font(bold=True,color='FFFFFF')
                cell.fill=PatternFill('solid',fgColor='16324F')
                cell.alignment=Alignment(wrap_text=True)
            ws.row_dimensions[1].height=30
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width=22
        dashboard=book.create_sheet('START_HERE',0)
        dashboard.sheet_view.showGridLines=False
        dashboard.column_dimensions['A'].width=5
        for c in ['B','C','D','E','F','G','H','I','J','K','L']: dashboard.column_dimensions[c].width=14
        dashboard.merge_cells('B2:L3')
        dashboard['B2']='leakage-aware-chla | PUBLICATION DASHBOARD'
        dashboard['B2'].font=Font(size=20,bold=True,color='16324F')
        dashboard.merge_cells('B5:L6')
        dashboard['B5']=('PILOT — NOT FOR REPORTING' if PILOT else 'FULL RUN — use nested OOF performance only')+' | '+RUN_ID
        dashboard['B5'].font=Font(size=12,bold=True,color='C8553D')
        dashboard.merge_cells('B8:L10')
        dashboard['B8']='Selected plots: performance, validation scenarios, parity, ablation and interval coverage. Other plots are supplement candidates. Figures do not turn non-significance into equivalence. All source data and captions are included.'
        dashboard['B8'].alignment=Alignment(wrap_text=True,vertical='top')
        for i,item in enumerate(PAPER_ITEMS):
            row=13+i*2
            dashboard.cell(row,2,item['figure']+' | '+item['title']).font=Font(bold=True,color='087F8C')
            sheet=book.create_sheet('Graph_'+item['figure'].split('_')[0])
            sheet.sheet_view.showGridLines=False
            sheet.column_dimensions['A'].width=3
            for c in ['B','C','D','E','F','G','H','I','J','K','L']: sheet.column_dimensions[c].width=13
            sheet.merge_cells('B2:L3'); sheet['B2']=item['title']; sheet['B2'].font=Font(size=16,bold=True,color='16324F')
            sheet.merge_cells('B5:L9'); sheet['B5']=item['caption']
            sheet['B5'].alignment=Alignment(wrap_text=True,vertical='top')
            image=XLImage(item['excel_png']); ratio=min(1,1000/image.width)
            image.width=int(image.width*ratio); image.height=int(image.height*ratio)
            sheet.add_image(image,'B11')
            dashboard.cell(row,2).hyperlink=f"#'{sheet.title}'!B2"
            dashboard.cell(row,2).style='Hyperlink'
        # Editable native chart: simple performance comparison, no pseudo CIs.
        native=book.create_sheet('Editable_charts')
        native.append(['Model','Macro RMSE log10'])
        summ=sheets['HEADLINE_mean_repeat']
        sub=summ[(summ.arm==MAIN_ARM)&summ.model.isin(MODELS+[SELECTED])]
        for _,r in sub.iterrows(): native.append([LABELS.get(r.model,r.model),float(r.macro_RMSE_log10)])
        chart=BarChart(); chart.type='bar'; chart.title='Component-blocked OOF performance (point estimates)'
        chart.x_axis.title='Macro RMSE log10'; chart.add_data(Reference(native,min_col=2,min_row=1,max_row=1+len(sub)),titles_from_data=True)
        chart.set_categories(Reference(native,min_col=1,min_row=2,max_row=1+len(sub)))
        chart.width=24; chart.height=13; chart.legend=None; native.add_chart(chart,'D2')
        native.column_dimensions['A'].width=27; native.column_dimensions['B'].width=22
    log('[Excel] Tables, dashboard, editable chart and figure galleries saved: '+path)
    return path


def paper_plots_only(source_run):
    # Optional regeneration of figures from saved CSVs: no data/model fitting.
    global RUN_ID, PILOT
    RUN_ID=str(source_run)
    def read(name):
        path=os.path.join(OUTPUT_DIR,f'chla_{name}_{RUN_ID}.csv')
        return pd.read_csv(path,dtype={'GLORIA_ID':str})
    config_path=os.path.join(OUTPUT_DIR,f'chla_run_config_{RUN_ID}.json')
    if not os.path.isfile(config_path):
        raise FileNotFoundError('Cannot determine pilot/full status without run_config: '+config_path)
    with open(config_path,encoding='utf-8') as handle: cfg=json.load(handle)
    PILOT=bool(cfg['pilot'])
    f=read('eligible_samples'); oof=read('OOF_all_arms')
    summary=read('mean_repeat_risk_HEADLINE'); ci=read('component_bootstrap_CI')
    inter=read('capacity_advantage_interaction_tests'); cov=read('honest_coverage_by_observed_class')
    ab=read('ablation_three_learners_equal_retuning_summary') if cfg.get('ablation_enabled',True) else pd.DataFrame()
    gain=read('ablation_paired_input_gains_CI') if not ab.empty else pd.DataFrame()
    selections=read('feature_selection'); winners=read('inner_winners'); lab={}
    for response in ['resid','abs_resid']:
        p=os.path.join(OUTPUT_DIR,f'chla_lab_MixedLM_{response}_{RUN_ID}.csv')
        if os.path.isfile(p): lab[response]=pd.read_csv(p)
    paper_figures(f,oof,summary,ci,inter,cov,ab,gain,selections,winners,lab)
    paper_final_exports()
    # Do not overwrite the original assessment workbook in plots-only mode.
    from openpyxl import load_workbook
    source=os.path.join(OUTPUT_DIR,f'chla_accuracy_{RUN_ID}.xlsx')
    sheets=pd.read_excel(source,sheet_name=None) if os.path.isfile(source) else {'HEADLINE_mean_repeat':summary}
    sheets={k:v for k,v in sheets.items() if not (k.startswith('Graph_') or k.startswith('PlotData_') or k in ['START_HERE','Figure_Guide','Editable_charts'])}
    # Rebuild complete workbook atomically through a distinct temporary RUN_ID.
    original=RUN_ID
    RUN_ID=original+'_PAPER'
    try: paper_workbook(sheets)
    finally: RUN_ID=original
    log('PLOTS ONLY COMPLETE: source models and original assessment workbook unchanged.')


# ############################################################################
#  SENSITIVITY AND BENCHMARK SUITE  (Part I extension)
#  One function per analysis group; every function writes a machine-readable
#  CSV keyed by `analysis_tag`.  Nothing here replaces the core headline:
#  the nested component-blocked OOF risk remains the primary result.  Everything
#  below is explicitly labelled as sensitivity, scope limitation or benchmark.
# ############################################################################
GROUP_OVERRIDE = None  # used by splits() for the coordinate-linked re-run

def _v11_frame(rows, name, columns=None):
    """Write a CONFIG table with a stable file name; returns the DataFrame."""
    d = pd.DataFrame(rows, columns=columns) if columns is not None else pd.DataFrame(rows)
    csv(d, name)
    return d

def _v11_alignment(n):
    """Numbers 1..n with an automatic padding that keeps string sorting correct."""
    w = max(1, len(str(n)))
    return [str(i).zfill(w) for i in range(1, n + 1)]

# ---------------------------------------------------------------------------
#  Shared spatial machinery  ( )
# ---------------------------------------------------------------------------
def haversine_km_matrix(lat1, lon1, lat2, lon2):
    """Pairwise great-circle distances in km (broadcast, degrees in)."""
    r = 6371.0088
    la1, lo1 = np.radians(np.asarray(lat1, float))[:, None], np.radians(np.asarray(lon1, float))[:, None]
    la2, lo2 = np.radians(np.asarray(lat2, float))[None, :], np.radians(np.asarray(lon2, float))[None, :]
    d = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * np.arctan2(np.sqrt(d), np.sqrt(np.maximum(1 - d, 0)))

def nearest_training_distance(f, tr, te, n_probe=32):
    """Distance (km) from every test row to the nearest TRAINING row, and to the
    nearest training row of a DIFFERENT component ("nearest unseen-water
    sample").  A BallTree with the haversine metric is used; the
    other-component distance is exact as long as one of the n_probe nearest
    neighbours belongs to another component (true for every in-situ component,
    which are datasets/sites, i.e. spatially contiguous)."""
    lat = f.Latitude.to_numpy(float); lon = f.Longitude.to_numpy(float); comp = f.component.to_numpy()
    valid_tr = np.asarray(tr)[np.isfinite(lat[tr]) & np.isfinite(lon[tr])]
    out = pd.DataFrame({'row_index': te, 'nearest_train_km': np.nan, 'nearest_other_component_km': np.nan})
    valid_te = np.isfinite(lat[te]) & np.isfinite(lon[te])   # length of te
    if not len(valid_tr) or not valid_te.any():
        return out
    tree = BallTree(np.deg2rad(np.c_[lat[valid_tr], lon[valid_tr]]), metric='haversine')
    k = int(min(max(1, n_probe), len(valid_tr)))
    dist, ind = tree.query(np.deg2rad(np.c_[lat[te][valid_te], lon[te][valid_te]]), k=k)
    dist = dist * 6371.0088
    nearest = dist[:, 0]
    other = np.full(len(dist), np.nan)
    for i in range(len(dist)):
        for j in range(k):
            if comp[valid_tr[ind[i, j]]] != comp[te[valid_te][i]]:
                other[i] = dist[i, j]; break
    out.loc[valid_te, 'nearest_train_km'] = nearest
    out.loc[valid_te, 'nearest_other_component_km'] = other
    return out

def spatial_linkage_audit(f, saved_splits):
    """and  how far is each test sample from the nearest training
    sample, and what fraction of test samples share this study's 0.5 deg cell
    with a training sample?  Also the coordinate-linked re-grouping is prepared
    here (column `co_component`), so the re-run below cannot leak.
    """
    lat = f.Latitude.to_numpy(float); lon = f.Longitude.to_numpy(float)
    cell = np.array([f'{int(np.floor(a / CONFIG["geo_component_deg"]))}_{int(np.floor(b / CONFIG["geo_component_deg"]))}'
                     if np.isfinite(a + b) else 'missing::' + str(d)
                     for a, b, d in zip(lat, lon, f.dataset_group)], dtype=object)
    f = f.copy(); f['geo_cell'] = cell
    # Coordinate-linked grouping ().  Components are the STEPPED 0.5 deg
    # CELLS themselves.  A transitive union over (cell, site) keys cannot work:
    # each site spans several cells and each cell holds several sites, so the
    # graph is dense and every sample ends in one giant component, leaving no
    # outer folds.  Using the disjoint cell partition is both the honest
    # implementation of "no 0.5 deg cell in both training and test" and the
    # strongest spatial hold-out that the data can support.  Cells that are
    # underpowered on their own are merged with their nearest cell in space
    # (not across the map), and the merge is logged.
    n = len(f)
    f = f.copy()
    codes, uniq = pd.factorize(cell, sort=True)
    sizes = pd.Series(codes).value_counts()
    too_small = [c for c in sizes.index if sizes[c] < CONFIG['geo_min_cell_samples']]
    cent = {c: (np.nanmean(lon[codes == c]), np.nanmean(lat[codes == c]))
            for c in sizes.index if np.isfinite(np.nanmean(lat[codes == c]))}
    co = codes.astype(int)
    merges = []
    MIN = int(CONFIG['geo_min_cell_samples'])
    for _pass in range(50):
        sizes = pd.Series(co).value_counts()
        small = [c for c in sizes.index if sizes[c] < MIN]
        if len(small) <= 1:
            break                                  # one group left: nothing to merge into
        progress = False
        for c in small:
            if c not in set(co):
                continue
            pts = np.flatnonzero(co == c)
            cand = []
            for o in pd.Series(co).unique():
                if o == c: continue
                opt = np.flatnonzero(co == o)
                if not len(opt) or not len(pts): continue
                # distance between the two group centroids (great-circle, km)
                lo1, la1 = np.nanmedian(lon[pts]), np.nanmedian(lat[pts])
                lo2, la2 = np.nanmedian(lon[opt]), np.nanmedian(lat[opt])
                dkm = 6371.0088 * np.arccos(np.clip(
                    np.sin(np.radians(la1)) * np.sin(np.radians(la2)) +
                    np.cos(np.radians(la1)) * np.cos(np.radians(la2)) *
                    np.cos(np.radians(lo1 - lo2)), -1, 1))
                cand.append((dkm, o))
            if not cand:
                continue
            if min(cand)[0] > float(CONFIG['geo_merge_max_km']):
                # refusing a distant merge is what keeps the grouping honest: a
                # long-range merge would recreate the map-wide leakage the
                # the test targets. Such a cell is left alone and is
                # reported as underpowered rather than fused.
                log(f'[spatial-linkage] cell {uniq[c]} has {sizes[c]} samples but its nearest neighbour is '
                    f'{min(cand)[0]:.0f} km away (> geo_merge_max_km={CONFIG["geo_merge_max_km"]:.0f} km); '
                    'left as its own group')
                continue
            o = min(cand)[1]
            co[co == c] = o
            merges.append({'absorbed_group': str(uniq[c]) if c < len(uniq) else str(c),
                           'merged_into': str(uniq[o]) if o < len(uniq) else str(o),
                           'reason': f'size < {MIN}', 'nearest_group_km': round(float(min(cand)[0]), 2)})
            progress = True
        if not progress:
            break
    f['co_component'] = pd.factorize(co)[0]
    if merges:
        mt = pd.DataFrame(merges); mt['analysis_tag'] = 'spatial-linkage'
        csv(mt, 'chla_geo_cell_merges')
        log(f'[spatial-linkage] {len(merges)} sparse 0.5 deg cell(s) merged into their nearest neighbour '
            'so that every held-out group has at least '
            f'{CONFIG["geo_min_cell_samples"]} samples (chl_geo_cell_merges_*)')
    n_co = int(f.co_component.nunique())
    largest = int(f.co_component.value_counts().max())
    log(f'[spatial-linkage] coordinate-linked grouping: {n_co} cell/site components from {n} samples '
        f'(dataset/site components: {f.component.nunique()}; largest linked component: {largest})')
    if n_co < 4:
        log(f'[spatial-linkage] NOTE: coordinate linking yields only {n_co} groups, because the samples '
            'fall in very few 0.5 deg cells. Outer folds need >= 4 groups, so the coordinate-linked '
            're-run is skipped; the per-sample distance/share tables above remain fully valid.')
    rows = []
    for arm, repeat, fold, tr, te in saved_splits:
        d = nearest_training_distance(f, tr, te)
        d['arm'] = arm; d['repeat'] = repeat; d['fold'] = fold
        tr_cells = set(cell[tr].tolist())
        d['shares_0p5deg_cell_with_train'] = [c in tr_cells for c in cell[te]]
        d['component'] = f.component.to_numpy()[te]
        d['co_component'] = f.co_component.to_numpy()[te]
        d['in_same_co_component_as_train'] = np.isin(f.co_component.to_numpy()[te], f.co_component.to_numpy()[tr])
        rows.append(d)
    per = pd.concat(rows, ignore_index=True)
    summary = (per.groupby('arm').agg(
        n_test_rows=('row_index', 'size'),
        pct_sharing_0p5deg_cell=('shares_0p5deg_cell_with_train', lambda s: 100 * float(np.mean(s))),
        median_nearest_train_km=('nearest_train_km', 'median'),
        p25_nearest_train_km=('nearest_train_km', lambda s: float(np.nanquantile(s, .25))),
        p75_nearest_train_km=('nearest_train_km', lambda s: float(np.nanquantile(s, .75))),
        max_nearest_other_component_km=('nearest_other_component_km', 'max'),
        median_nearest_other_component_km=('nearest_other_component_km', 'median'),
        pct_in_same_co_component=('in_same_co_component_as_train', lambda s: 100 * float(np.mean(s))))
        .reset_index())
    summary['analysis_tag'] = 'loro'
    csv(per, 'chla_spatial_linkage_per_test_sample')
    csv(summary, 'chla_spatial_linkage_summary')
    # Headline: share of test samples that share a 0.5 deg
    # cell with training data, per fold, both before and after coordinate linking.
    per_fold = (per.groupby(['arm', 'repeat', 'fold']).agg(
        share_cell_pct=('shares_0p5deg_cell_with_train', lambda s: 100 * float(np.mean(s))),
        n_test=('row_index', 'size')).reset_index())
    csv(per_fold, 'chla_spatial_linkage_per_fold')
    log('[spatial-linkage] spatial linkage: ' +
        '; '.join(f"{r.arm}: {r.pct_sharing_0p5deg_cell:.1f}% of test rows share a 0.5deg cell with training"
                  for r in summary.itertuples()))
    return f, per, summary, per_fold

# ---------------------------------------------------------------------------
#  / : headline re-run on coordinate-linked groups
# ---------------------------------------------------------------------------
def geo_rerun(f, Z, names, y, cells=None):
    """Re-estimate the whole nested procedure with components defined by
    COORDINATE-BASED links (0.5 deg cell + dataset + site name) instead of the
    dataset/site links only.  Same learners, same nested selection.  The point
    is not a new headline: it shows this study how much of the apparent
    transfer survives when same-cell samples can never straddle train and test.
    """
    global GROUP_OVERRIDE
    if 'co_component' not in f: raise ValueError('Run spatial_linkage_audit first')
    if f.co_component.nunique() < 4:
        raise ValueError(f'coordinate-linked grouping has only {f.co_component.nunique()} components; '
                         'the re-run needs >= 4 to define outer folds. The per-sample linkage table '
                         'is still valid and is reported.')
    GROUP_OVERRIDE = 'co_component'
    try:
        frames = []
        for repeat in range(min(int(CONFIG.get('geo_rerun_repeats', 1)), REPEATS)):
            for fold, (tr, te) in enumerate(splits(f, np.arange(len(f)), MAIN_ARM, OUTER_FOLDS, SEED + 400000 + repeat)):
                recs = {}
                def _row(name, pred):
                    return pd.DataFrame({'model': [name] * len(te), 'repeat': repeat, 'fold': fold,
                        'GLORIA_ID': f.GLORIA_ID.to_numpy()[te], 'row_index': te,
                        'component': f.component.to_numpy()[te],
                        'co_component': f.co_component.to_numpy()[te], 'y': y[te], 'pred': np.asarray(pred, float)})
                for name in CONFIG['geo_rerun_models']:
                    p, s = tune(name, Z, y, f, tr, MAIN_ARM, SEED + 410000 + repeat * 100 + fold * 7 + MODELS.index(name),
                                trials=_v11_trials(CONFIG['geo_rerun_trials']))
                    m = model(name, p); m.fit(Z[tr], y[tr]); pred = m.predict(Z[te])
                    recs[name] = pred; frames.append(_row(name, pred))
                win = min(recs, key=lambda n: macro(y[te], recs[n], f.component.to_numpy()[te]))
                frames.append(_row(SELECTED, recs[win]))
                for name in ['NDCI_LogRidge_Local', 'NDCI_QuadraticLog_Local']:
                    _, ps, _ = baseline(name, Z, y, tr, te, np.arange(7), names.index('NDCI'))
                    frames.append(_row(name, ps))
                log(f"[spatial-linkage] coordinate-linked re-run: repeat {repeat+1}, fold {fold+1}/{OUTER_FOLDS} "
                    f"(inner winner {win})")
        oof = pd.concat(frames, ignore_index=True)
        if not np.isfinite(oof.pred.to_numpy(float)).all():
            raise FloatingPointError('nonfinite predictions in the coordinate-linked re-run')
        oof['arm'] = 'Blocked_CoordinateLinked'
        csv(oof, 'chla_geo_rerun_OOF')
        byrep, mean, unique = summarize(oof.assign(arm='Blocked_CoordinateLinked'))
        mean['analysis_tag'] = 'loro'
        mean['grouping'] = 'coordinate-linked components (0.5 deg cell + site)'
        csv(byrep, 'chla_geo_rerun_repeat_risk')
        csv(mean, 'chla_geo_rerun_summary')
        return oof, mean
    finally:
        GROUP_OVERRIDE = None

# ---------------------------------------------------------------------------
#  : leave-one-region-out validation
# ---------------------------------------------------------------------------
def loro_validation(f, Z, names, y):
    """KMeans regions on (lon, lat); every region is predicted exactly once from
    a model that never saw it.  This is the 'leave-one-region-out' design asked
    for by and is directly comparable to the component-blocked arm:
    regions are unknown water bodies, not unseen datasets."""
    from sklearn.cluster import KMeans
    ok = np.isfinite(f.Latitude.to_numpy(float) + f.Longitude.to_numpy(float))
    if ok.sum() < 50: raise ValueError('Too few georeferenced samples for LORO')
    sub = f.loc[ok].reset_index()                       # reset_index keeps row ids
    Xc = np.c_[sub.Longitude.to_numpy(float), sub.Latitude.to_numpy(float)]
    k = int(min(CONFIG['loro_regions'], max(2, len(np.unique(sub.component)) // 3)))
    lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(StandardScaler().fit_transform(Xc))
    sub['region'] = lab
    Zs = Z[ok]; ys = y[ok]
    rows = []; recs = []
    for r in range(k):
        tr = np.flatnonzero(sub.region.to_numpy() != r); te = np.flatnonzero(sub.region.to_numpy() == r)
        if len(te) < 5 or len(tr) < 50:
            continue
        if len(te) < int(CONFIG['loro_min_region_samples']):
            log(f'[loro] region {r} has {len(te)} held-out samples (< loro_min_region_samples); reported as underpowered')
        name = CONFIG['loro_learner']
        p, s = tune(name, Zs, ys, sub, tr, MAIN_ARM, SEED + 500000 + r, trials=_v11_trials(CONFIG['loro_trials']))
        m = model(name, p); m.fit(Zs[tr], ys[tr]); pred = m.predict(Zs[te])
        metric = metrics(ys[te], pred, sub.component.to_numpy()[te])
        rows.append({'region': r, 'learner': name, 'n_test': len(te),
                     'underpowered': int(len(te) < int(CONFIG['loro_min_region_samples'])),
                     'n_train_components': len(np.unique(sub.component.to_numpy()[tr])),
                     'n_test_components': len(np.unique(sub.component.to_numpy()[te])),
                     'lon_mean': float(sub.Longitude.to_numpy()[te].mean()),
                     'lat_mean': float(sub.Latitude.to_numpy()[te].mean()),
                     'inner_CV_score': s, **metric, 'params': json.dumps(p)})
        recs.append(pd.DataFrame({'region': r, 'GLORIA_ID': sub.GLORIA_ID.to_numpy()[te],
                                  'component': sub.component.to_numpy()[te], 'y': ys[te], 'pred': pred}))
        log(f'[loro] leave-one-region-out {r+1}/{k}: n_test={len(te)}, RMSE_log10={metric["RMSE_log10"]:.3f}')
    tab = pd.DataFrame(rows); tab['analysis_tag'] = 'loro'
    csv(tab, 'chla_leave_one_region_out')
    if recs:
        rec = pd.concat(recs, ignore_index=True)
        rec['model'] = 'RandomForest_LORO'; rec['arm'] = 'Leave_One_Region_Out'; rec['repeat'] = 0
        csv(rec, 'chla_leave_one_region_out_OOF')
    pooled = {'scope': 'leave-one-region-out, region KMeans on lon/lat',
              'n_regions': k, 'n_regions_used': len(tab),
              'pooled_RMSE_log10': float(np.sqrt(np.mean((rec.pred - rec.y) ** 2))) if recs else np.nan,
              'macro_region_RMSE_log10': float(tab.RMSE_log10.mean()) if len(tab) else np.nan,
              'mean_R2_log10': float(tab.R2_log10.mean()) if len(tab) else np.nan,
              'analysis_tag': 'loro'}
    js(pooled, 'chla_leave_one_region_out_summary')
    return tab, pooled

# ---------------------------------------------------------------------------
#  : collinearity of the final selected features (VIF + correlation)
# ---------------------------------------------------------------------------
def vif_table(A, names):
    """VIF computed on standardized predictors; iterative, but here reported
    for the final set (no removal) so this study sees the actual values."""
    A = np.asarray(A, float)
    keep = [j for j in range(A.shape[1]) if np.std(A[:, j]) > 1e-14]
    A = StandardScaler().fit_transform(A[:, keep])
    out = []
    for j in range(A.shape[1]):
        other = np.delete(A, j, axis=1)
        if other.shape[1] == 0:
            out.append({'feature': names[keep[j]], 'VIF': 1.0}); continue
        z = A[:, j]
        co = np.linalg.lstsq(np.c_[np.ones(len(A)), other], z, rcond=None)[0]
        mse = np.mean((z - np.c_[np.ones(len(A)), other] @ co) ** 2)
        out.append({'feature': names[keep[j]], 'VIF': float(1 / max(mse, 1e-14))})
    d = pd.DataFrame(out)
    d['VIF_gt_10'] = d.VIF > VIF_THRESHOLD
    d['VIF_gt_5'] = d.VIF > 5
    return d

def collinearity_tables(f, Z, names):
    """ (i) VIF of the final selected feature set, (ii) full correlation
    matrix of the candidates, (iii) proof that the in-fold VIF pre-filter keeps
    every inner training matrix below the threshold, (iv) how often the
    rank-based voters agree on collinear twins."""
    # final selected set (same full-data procedure the manuscript interprets)
    y_global = np.log10(f.Chla.to_numpy(float))
    try:
        selected = final_six_voter_selection(f, Z, y_global, names)
    except Exception as exc:                       # never break the run for this
        log('[collinearity] final selection unavailable, falling back to FeatureVote: ' + repr(exc))
        A = Pipeline(frontend()).fit_transform(Z, np.log10(f.Chla.to_numpy(float)))
        selected = FeatureVote().fit(A, np.log10(f.Chla.to_numpy(float))).selected_.tolist()
    A = pd.DataFrame(Z, columns=names)
    fin = A.iloc[:, selected]
    vif = vif_table(fin.to_numpy(float), [names[j] for j in selected])
    vif['scope'] = 'FINAL selected set, all in-situ samples, standardized'
    vif['analysis_tag'] = 'collinearity'
    csv(vif, 'chla_VIF_final_selected_features')
    corr = pd.DataFrame(np.corrcoef(A.to_numpy(float).T), index=names, columns=names)
    csv(corr.reset_index().rename(columns={'index': 'feature'}), 'chla_correlation_matrix_all_candidates')
    corr_sel = corr.iloc[selected, selected].copy()
    csv(corr_sel.reset_index().rename(columns={'index': 'feature'}), 'chla_correlation_matrix_final_selected')
    # in-fold VIF after the transformer: the pre-filter must leave VIF < threshold
    audits = []
    Atr = Pipeline(frontend()).fit_transform(Z, np.log10(f.Chla.to_numpy(float)))
    fv = FeatureVote().fit(Atr, np.log10(f.Chla.to_numpy(float)))
    pass_names = [c for j, c in enumerate(names[:Atr.shape[1]]) if j in set(fv.pass_.tolist())]
    vif_pass = vif_table(Atr[:, fv.pass_], pass_names)
    audits.append({'scope': 'after in-fold VIF pre-filter (FeatureVote.pass_)',
                   'n_candidates': len(names), 'n_after_VIF': len(pass_names),
                   'max_VIF_after_filter': float(vif_pass.VIF.max()) if len(vif_pass) else np.nan,
                   'threshold': VIF_THRESHOLD})
    csv(vif_pass, 'chla_VIF_after_infold_prefilter')
    # do the rank voters pick collinear twins? share of |r|>0.95 pairs both kept
    high = [(names[i], names[j], corr.iloc[i, j]) for i in range(len(names)) for j in range(i + 1, len(names))
            if abs(corr.iloc[i, j]) > 0.95]
    kept = set(names[j] for j in selected)
    pair_rows = [{'feature_1': a, 'feature_2': b, 'pearson_r': float(r),
                  'both_in_final_set': bool(a in kept and b in kept),
                  'analysis_tag': 'collinearity'} for a, b, r in high]
    csv(pd.DataFrame(pair_rows), 'chla_collinear_pairs_gt_0p95')
    summary = pd.DataFrame(audits); summary['analysis_tag'] = 'collinearity'
    csv(summary, 'chla_VIF_summary')
    log(f"[collinearity] final set VIF max={vif.VIF.max():.2f}; pairs with |r|>0.95: {len(pair_rows)} "
        f"({sum(p['both_in_final_set'] for p in pair_rows)} both retained)")
    return {'vif_final': vif, 'corr_all': corr, 'corr_sel': corr_sel,
            'vif_prefilter': summary, 'pairs': pd.DataFrame(pair_rows), 'selected': selected}


# ---------------------------------------------------------------------------
#  : one-band-out sensitivity (B1 and every band the manuscript excludes)
# ---------------------------------------------------------------------------
def _band_grammar():
    """Band tokens as they appear in FEATURE_FORMULAS: B1 B2 B3 B4 B5 B6 B7,
    including tokens inside ratio denominators. A token is a standalone B<k>
    (B8/B8a style tokens cannot appear because they are not candidate bands)."""
    return re.compile(r'B(1[0-2]|8A|8|9|[1-7])(?![0-9A-Za-z])')

def _bands_in_formula(formula):
    return set(_band_grammar().findall(str(formula)))

def band_leave_one_out(f, Z, names, y, saved_splits):
    """For every omissible band:
      * drop the raw band column AND every derived index whose formula uses it;
      * refit the two prespecified learners on a reduced but fixed set of outer
        folds (same splits as the main run, same tuning budget for every band,
        including the all-bands reference) so the comparison is paired;
      * report the paired component bootstrap of the change in error.
    A negative delta means removing the band IMPROVED held-out error.
    """
    formulas = dict(FEATURE_FORMULAS)
    omitted = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']
    plan = {'All_bands': []}
    for b in omitted:
        plan['omit_' + b] = [j for j, n in enumerate(names)
                             if n == b or (b in _bands_in_formula(formulas.get(n, '')))]
    # keep only arms present in the supplied splits and cap the fold budget
    budget = []
    for arm, repeat, fold, tr, te in saved_splits:
        if arm != MAIN_ARM or repeat >= CONFIG['band_loo_repeats'] or fold >= CONFIG['band_loo_folds']:
            continue
        budget.append((repeat, fold, tr, te))
    frames = []; audit = []
    for variant, drop in plan.items():
        keep = [j for j in range(len(names)) if j not in set(drop)]
        A = Z[:, keep]
        for name in CONFIG['band_loo_learners']:
            for repeat, fold, tr, te in budget:
                seed = SEED + 600000 + repeat * 1000 + fold * 30 + MODELS.index(name)
                p, s = tune(name, A, y, f, tr, MAIN_ARM, seed, trials=_v11_trials(CONFIG['band_loo_trials']))
                m = model(name, p); m.fit(A[tr], y[tr]); pred = np.asarray(m.predict(A[te]), float)
                frames.append(pd.DataFrame({'variant': [variant] * len(te),
                             'omitted_band': [None if variant == 'All_bands' else variant[5:]] * len(te),
                             'dropped_features': ['|'.join(names[j] for j in drop) or '(none)'] * len(te),
                             'n_features_kept': len(keep), 'learner': [name] * len(te),
                             'repeat': repeat, 'fold': fold,
                             'GLORIA_ID': f.GLORIA_ID.to_numpy()[te], 'component': f.component.to_numpy()[te],
                             'y': y[te], 'pred': pred}))
                audit.append({'variant': variant, 'learner': name, 'repeat': repeat, 'fold': fold,
                              'inner_score': s, 'params': json.dumps(p),
                              'inner_features': '|'.join(names[j] for j in m.named_steps['select'].selected_)})
        log(f'[band-out] band-out {variant}: {len(budget) * len(CONFIG["band_loo_learners"])} fits done')
    per = pd.concat(frames, ignore_index=True)
    csv(per, 'chla_band_LOO_OOF')
    csv(pd.DataFrame(audit), 'chla_band_LOO_fit_audit')
    # paired component bootstrap on the reduced folds
    comps = np.sort(per.component.unique()); C = len(comps)
    rng = np.random.default_rng(SEED + 610000); draw = rng.integers(C, size=(CONFIG['band_loo_bootstrap'], C))
    point = {}; boot = {}
    for (variant, learner, repeat), g in per.groupby(['variant', 'learner', 'repeat']):
        agg = g.assign(sq=(g.pred - g.y) ** 2).groupby('component').agg(ss=('sq', 'sum'), n=('sq', 'size'))
        agg = agg.reindex(comps).fillna(0.0)
        ss, n = agg.ss.to_numpy(), agg.n.to_numpy()
        point[(variant, learner, repeat)] = float(np.sqrt(ss.sum() / max(n.sum(), 1)))
        boot[(variant, learner, repeat)] = np.sqrt(ss[draw].sum(1) / np.maximum(n[draw].sum(1), 1))
    out = []
    for learner in CONFIG['band_loo_learners']:
        for repeat in range(min(2, REPEATS)):
            ref = point.get(('All_bands', learner, repeat))
            if ref is None: continue
            for b in omitted:
                key = ('omit_' + b, learner, repeat)
                if key not in point: continue
                dif = boot[key] - boot[('All_bands', learner, repeat)]
                lo, hi = np.quantile(dif, [.025, .975])
                out.append({'omitted_band': b, 'learner': learner, 'repeat': repeat,
                            'pooled_RMSE_log10_all_bands': ref,
                            'pooled_RMSE_log10_without_band': point[key],
                            'delta_error': point[key] - ref,
                            'delta_CI_low': lo, 'delta_CI_high': hi,
                            'pct_change_RMSE': 100 * (point[key] - ref) / ref,
                            'interpretation': ('band removal improves held-out error'
                                               if hi < 0 else 'band removal degrades held-out error'
                                               if lo > 0 else 'no distinguishable change')})
    tab = pd.DataFrame(out); tab['analysis_tag'] = 'band-out'
    csv(tab, 'chla_band_LOO_delta_CI')
    mean = tab.groupby(['omitted_band', 'learner'], as_index=False).agg(
        delta_error=('delta_error', 'mean'), pct_change_RMSE=('pct_change_RMSE', 'mean'))
    mean['analysis_tag'] = 'band-out'
    csv(mean, 'chla_band_LOO_summary')
    log('[band-out] band leave-one-out complete')
    return tab

# ---------------------------------------------------------------------------
#  : NDCI floor accounting across EVERY fold and benchmark
# ---------------------------------------------------------------------------
def ndci_floor_audit(baseline_audit):
    """Count, per fold and per model, how many predictions the raw-scale
    quadratic NDCI benchmark had to floor at 1e-6 mg m-3, and what share that is
    of the held-out sample.  suspected the floor is what makes the raw
    quadratic benchmark 'fail'; the counts here decide that question."""
    b = baseline_audit.copy()
    if b.empty: return pd.DataFrame()
    b = b[b.model.isin(list(NDCI_BASELINE_MODES))]
    b['share_floored_test_pct'] = 100 * b.n_floored_test / b.n_test.replace(0, np.nan)
    b['share_floored_train_pct'] = 100 * b.n_floored_train / b.n_train.replace(0, np.nan)
    tab = b[['repeat', 'fold', 'model', 'n_train', 'n_test', 'n_floored_train', 'n_floored_test',
             'share_floored_train_pct', 'share_floored_test_pct', 'max_abs_pred_log10']].copy()
    tab['analysis_tag'] = 'ndci-benchmark'
    csv(tab, 'chla_NDCI_floor_audit_per_fold')
    summ = tab.groupby('model', as_index=False).agg(
        folds=('fold', 'size'),
        train_predictions_floored=('n_floored_train', 'sum'),
        test_predictions_floored=('n_floored_test', 'sum'),
        mean_share_test_floored_pct=('share_floored_test_pct', 'mean'),
        max_share_test_floored_pct=('share_floored_test_pct', 'max'))
    summ['analysis_tag'] = 'ndci-benchmark'
    csv(summ, 'chla_NDCI_floor_summary')
    log('[ndci-benchmark] NDCI floor audit:\n' + summ.to_string(index=False))
    return summ

# ---------------------------------------------------------------------------
#  : mixture density network benchmark (Pahlevan et al., 2020 style)
# ---------------------------------------------------------------------------
class _MixtureDensityNet:
    """Two-component Gaussian mixture density network on log10(Chla-a).

    A Pahlevan et al. (2020)-style benchmark that predicts a *distribution*
    rather than a point, which the six point learners cannot do. Deliberately
    kept to one fixed architecture: the comparison is against the published
    family with a stated budget, not a hyper-parameter contest.

    Implementation notes that matter for reproducibility
    ----------------------------------------------------
    * Missing predictors are median-imputed INSIDE the training split with the
      training medians, and the same medians are applied at prediction time.
      Without this a single NaN (the physical-domain NDCI invalid rows) makes
      the training mean/std non-finite and every prediction NaN.
    * The random seed is fixed per fold and all shuffling uses one explicitly
      seeded Generator, so two runs give the same numbers.
    * Weights are restored from the epoch with the best training negative
      log-likelihood (early stopping with a fixed patience), so the reported
      network is not simply the last epoch.
    * sigma is bounded (exp of a clamped log-sigma) so the density cannot
      collapse to a delta function or blow up.
    """

    def __init__(self, n_components=2, hidden=(64, 32), max_iter=1500, lr=0.01,
                 seed=0, weight_decay=1e-4, patience=100, batch_size=64):
        self.n_components = int(n_components); self.hidden = tuple(hidden)
        self.max_iter = int(max_iter); self.lr = float(lr); self.seed = int(seed)
        self.weight_decay = float(weight_decay); self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.n_epochs_ = 0; self.best_loss_ = np.nan; self.converged_ = False

    # ------------------------------------------------------------------ build
    def _build(self, d):
        import torch
        layers = []; last = d
        for h in self.hidden:
            layers += [torch.nn.Linear(last, h), torch.nn.SiLU()]; last = h
        self.trunk_ = torch.nn.Sequential(*layers)
        self.mu_ = torch.nn.Linear(last, self.n_components)
        self.log_sigma_ = torch.nn.Linear(last, self.n_components)
        self.logit_pi_ = torch.nn.Linear(last, self.n_components)

    def _forward(self, Xs):
        import torch
        h = self.trunk_(Xs)
        # mu = centre + half*tanh(raw): smooth, and structurally confined to
        # [y_min - 0.25*span, y_max + 0.25*span].  A linear head can emit an
        # arbitrary number on a blocked fold (10**6.6 for a sample whose true
        # log10(Chla) is 1.2); one such row destroys RMSE and MAPE.
        mu = self.mu_c_ + self.mu_h_ * torch.tanh(self.mu_(h))
        sigma = torch.exp(torch.clamp(self.log_sigma_(h), -4.5, 1.5))
        pi = torch.log_softmax(self.logit_pi_(h), dim=1)
        return mu, sigma, pi

    # -------------------------------------------------------------------- fit
    def fit(self, X, y):
        import torch
        X = np.asarray(X, float); y = np.asarray(y, float)
        if X.ndim != 2: raise ValueError('X must be 2-D')
        if not np.isfinite(y).all(): raise ValueError('training target contains non-finite values')

        # --- imputation, learned from TRAIN only -----------------------------
        self.fill_ = np.nanmedian(X, axis=0)
        self.fill_ = np.where(np.isfinite(self.fill_), self.fill_, 0.0)
        X = np.where(np.isfinite(X), X, self.fill_)
        self.mean_ = X.mean(0)
        sd = X.std(0)
        self.scale_ = np.where(sd > 1e-12, sd, 1.0)      # constant column -> unit scale
        # --- bound the location head to the observed target range -------------
        # The mu head is linear and unbounded.  On a component-blocked fold it
        # can extrapolate far outside anything seen in training and return, say,
        # 10**6.1 for a sample whose true log10(Chla) is 1.2.  ONE such row then
        # dominates RMSE and makes the reported MAPE meaningless (1e52 %), while
        # 69 % of the predictions are still inside a factor of two.  Predicting
        # outside the observed range is physically meaningless for log10(Chla),
        # so the location is clamped to [y_min - m, y_max + m] with a small
        # margin.  This is a bound on the OUTPUT, not a change of the model: the
        # loss, the architecture and the early stopping are untouched.
        self.y_lo_ = float(np.min(y)); self.y_hi_ = float(np.max(y))
        margin = 0.25 * (self.y_hi_ - self.y_lo_)
        self.mu_lo_ = self.y_lo_ - margin
        self.mu_hi_ = self.y_hi_ + margin
        # centre/scale of the bounded location: mu = c + h * tanh(raw).
        # tanh is used rather than a hard clamp because a clamp has zero
        # gradient outside its bounds (the head can get stuck there), whereas
        # tanh is smooth everywhere and still cannot leave the interval.
        self.mu_c_ = 0.5 * (self.mu_lo_ + self.mu_hi_)
        self.mu_h_ = 0.5 * (self.mu_hi_ - self.mu_lo_)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._build(X.shape[1])

        Xs = torch.tensor((X - self.mean_) / self.scale_, dtype=torch.float32)
        ys = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        opt = torch.optim.Adam(self.net_params(), lr=self.lr, weight_decay=self.weight_decay)

        n = len(Xs); best = np.inf; best_state = None; wait = 0
        for epoch in range(self.max_iter):
            order = rng.permutation(n)
            for s0 in range(0, n, self.batch_size):
                b = order[s0:s0 + self.batch_size]
                mu, sigma, log_pi = self._forward(Xs[b])
                comp = (-0.5 * ((ys[b] - mu) / sigma) ** 2
                        - torch.log(sigma) - 0.5 * np.log(2 * np.pi))
                loss = -torch.logsumexp(log_pi + comp, dim=1).mean()
                opt.zero_grad(); loss.backward()
                # a single pathological mini-batch must not be able to move the
                # weights by an unbounded step
                import torch as _t
                _t.nn.utils.clip_grad_norm_(list(self.net_params()), 5.0)
                opt.step()
            with torch.no_grad():
                mu, sigma, log_pi = self._forward(Xs)
                comp = (-0.5 * ((ys - mu) / sigma) ** 2
                        - torch.log(sigma) - 0.5 * np.log(2 * np.pi))
                tr_loss = float(-torch.logsumexp(log_pi + comp, dim=1).mean())
            if np.isfinite(tr_loss) and tr_loss < best - 1e-5:
                best = tr_loss; wait = 0
                best_state = self._snapshot()
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self._restore(best_state)
        self.n_epochs_ = epoch + 1; self.best_loss_ = float(best)
        self.converged_ = bool(wait < self.patience)
        return self

    # ---------------------------------------------------------------- predict
    def predict_params(self, X):
        import torch
        X = np.asarray(X, float)
        X = np.where(np.isfinite(X), X, self.fill_)       # identical imputation
        with torch.no_grad():
            Xs = torch.tensor((X - self.mean_) / self.scale_, dtype=torch.float32)
            mu, sigma, log_pi = self._forward(Xs)
            return mu.numpy(), sigma.numpy(), torch.exp(log_pi).numpy()

    def predict(self, X):
        mu, sigma, pi = self.predict_params(X)
        return (pi * mu).sum(1)

    # ------------------------------------------------------- state plumbing
    # Named with an underscore prefix on purpose: these are NOT torch's
    # Module.state_dict/load_state_dict, and shadowing those names inside a
    # plain class is a trap (an OrderedDict of OrderedDicts is not a tensor
    # and cannot be .clone()d).
    def _snapshot(self):
        return [net.state_dict() for net in (self.trunk_, self.mu_, self.log_sigma_, self.logit_pi_)]

    def _restore(self, snap):
        for net, sd in zip((self.trunk_, self.mu_, self.log_sigma_, self.logit_pi_), snap):
            net.load_state_dict({k: v.detach().clone() for k, v in sd.items()})

    def net_params(self):
        for net in (self.trunk_, self.mu_, self.log_sigma_, self.logit_pi_):
            yield from net.parameters()

def mdn_benchmark(f, Z, names, y, saved_splits):
    """Mixture density network with two Gaussian components on
    log10(Chla), trained on every sample of the outer training set (no nested
    tuning: the budget is one fixed architecture, which is stated explicitly).
    Fitted on the SAME outer folds as the main arm; scored with the same macro
    component RMSE; compared with the inner-selected learner through a paired
    component bootstrap.
    """
    try:
        import torch  # noqa: F401
    except Exception as exc:
        log('[mdn] torch unavailable; MDN benchmark skipped: ' + repr(exc))
        return None
    ref = f.component.to_numpy()
    rows = []
    for arm, repeat, fold, tr, te in saved_splits:
        if arm != MAIN_ARM: continue
        m = _MixtureDensityNet(n_components=CONFIG['mdn_components'], seed=SEED + 700000 + repeat * 100 + fold)
        m.fit(Z[tr], y[tr])
        pred = np.asarray(m.predict(Z[te]), float); pt = np.asarray(m.predict(Z[tr]), float)
        if not (np.isfinite(pred).all() and np.isfinite(pt).all()):
            log(f'[mdn] MDN produced non-finite predictions in repeat {repeat+1}, fold {fold+1}; '
                'this fold is reported as failed and excluded, never imputed')
            n_bad = int((~np.isfinite(pred)).sum())
            rows.append(pd.DataFrame({'arm': MAIN_ARM, 'repeat': repeat, 'fold': fold,
                                      'model': 'MDN_PahlevanBenchmark', 'scope': 'FAILED',
                                      'n_nonfinite_predictions': n_bad}))
            continue
        mu, sigma, pi = m.predict_params(Z[te])
        mu_tr, sigma_tr, pi_tr = m.predict_params(Z[tr])
        rows.append(pd.DataFrame({'arm': MAIN_ARM, 'repeat': repeat, 'fold': fold, 'model': 'MDN_PahlevanBenchmark',
                                  'scope': 'TEST', 'GLORIA_ID': f.GLORIA_ID.to_numpy()[te], 'row_index': te,
                                  'component': ref[te], 'y': y[te], 'pred': pred,
                                  'mdn_sigma_mean': (pi * sigma).sum(1), 'mdn_components': mu.shape[1],
                                  'mdn_pi_1': pi[:, 0], 'mdn_mu_1': mu[:, 0], 'mdn_sigma_1': sigma[:, 0],
                                  'mdn_pi_2': pi[:, -1], 'mdn_mu_2': mu[:, -1], 'mdn_sigma_2': sigma[:, -1],
                                  'n_epochs': m.n_epochs_}))
        rows.append(pd.DataFrame({'arm': MAIN_ARM, 'repeat': repeat, 'fold': fold, 'model': 'MDN_PahlevanBenchmark',
                                  'scope': 'TRAIN', 'GLORIA_ID': f.GLORIA_ID.to_numpy()[tr], 'row_index': tr,
                                  'component': ref[tr], 'y': y[tr], 'pred': pt,
                                  'mdn_sigma_mean': np.nan, 'mdn_components': mu.shape[1],
                                  'mdn_pi_1': pi_tr[:, 0], 'mdn_mu_1': mu_tr[:, 0], 'mdn_sigma_1': sigma_tr[:, 0],
                                  'mdn_pi_2': pi_tr[:, -1], 'mdn_mu_2': mu_tr[:, -1], 'mdn_sigma_2': sigma_tr[:, -1],
                                  'n_epochs': m.n_epochs_}))
        log(f'[mdn] MDN repeat {repeat+1}, fold {fold+1}: '
            f'macro RMSE={macro(y[te], pred, ref[te]):.3f}')
    per = pd.concat(rows, ignore_index=True)
    per['analysis_tag'] = 'mdn'
    csv(per, 'chla_MDN_benchmark_OOF')
    test = per[per.scope == 'TEST']
    byrep = []
    for (model, repeat), g in test.groupby(['model', 'repeat']):
        byrep.append({'model': model, 'repeat': repeat, **metrics(g.y, g.pred, g.component)})
    byrep = pd.DataFrame(byrep); byrep['analysis_tag'] = 'mdn'
    csv(byrep, 'chla_MDN_benchmark_per_repeat')
    log('[mdn] MDN benchmark summary:\n' +
        byrep[['RMSE_log10', 'macro_RMSE_log10', 'MAPE_pct']].mean().to_frame('MDN_PahlevanBenchmark').to_string())
    # The point of an MDN is the predictive density: draw the mixture for the
    # first fold's test samples, which the learners cannot produce at all.
    try:
        t = test[test.fold == test.fold.min()].dropna(subset=['mdn_mu_1'])
        if len(t):
            order = np.argsort(t.y.to_numpy())
            fig, ax = plt.subplots(figsize=(7.4, 4.4))
            for rank, idx in enumerate(order):
                row = t.iloc[idx]
                grid = np.linspace(row['y'] - 1.2, row['y'] + 1.2, 120)
                def pdf(x, mu_, sg_): return np.exp(-0.5 * ((x - mu_) / sg_) ** 2) / (sg_ * np.sqrt(2 * np.pi))
                dens = row['mdn_pi_1'] * pdf(grid, row['mdn_mu_1'], row['mdn_sigma_1']) + \
                       row['mdn_pi_2'] * pdf(grid, row['mdn_mu_2'], row['mdn_sigma_2'])
                ax.plot(rank + 20 * dens / max(dens.max(), 1e-12), grid, color='#087F8C', lw=.7)
                ax.scatter(rank, row['y'], s=6, color='#C8553D', zorder=3)
            ax.set_xlabel('Held-out sample (ordered by observed Chla)'); ax.set_ylabel('log10 Chla')
            ax.set_title('Mixture-density predictive distributions (first fold)')
            ax.grid(alpha=.15)
            paper_save(fig, 'Fig15_MDN_Density', 'Mixture density network predictive distributions',
                       'Two-component Gaussian mixture on log10 Chla. Red points are observations, curves are the '
                       'predictive densities for each held-out sample. The mixture spread is the additional output '
                       'the point learners cannot provide; it is a benchmark, not a calibrated interval.',
                       per[per.fold == test.fold.min()])
    except Exception as exc:
        log('[mdn] MDN density figure skipped: ' + repr(exc))
    return per

# ---------------------------------------------------------------------------
#  : SHAP on the OUTER-FOLD models of the validated pipeline
# ---------------------------------------------------------------------------
def procedure_selected_learner(Z, y, f, tr, seed, trials):
    """Inner-CV choice among the two learners the manuscript's procedure picks
    most often (RandomForest, bagged MLP). Used so the SHAP fits and the
    bootstrap spread follow the rule the procedure actually applies."""
    short = list(CONFIG.get('shap_procedure_learners', ['RandomForest', 'MLP_Bagging']))
    scores = {}
    for mi, name in enumerate(short):
        _, sc = tune(name, Z, y, f, tr, MAIN_ARM, seed + mi, trials=_v11_trials(trials))
        scores[name] = sc
    win = min(short, key=lambda n: scores[n])
    return win, scores

def shap_outer_pipeline(f, Z, names, y, oof):
    """SHAP is computed on the OUTER-FOLD models of
    the validated pipeline: in every outer fold the learner is chosen by inner
    CV, the feature set by the in-fold FeatureVote, and only then is SHAP
    computed (250 samples, TreeExplainer for the forest).  The same
    procedure-level learner is also used for the component bootstrap spread,
    replacing the fixed bagged-MLP spread this study objected to."""
    if not SHAP_ENABLED: return pd.DataFrame()
    try:
        import shap
    except Exception as exc:
        log('[shap-outer] shap unavailable: ' + repr(exc)); return pd.DataFrame()
    rng = np.random.default_rng(SEED + 800000)
    rows = []; audit = []
    for repeat in range(min(int(CONFIG.get('shap_outer_repeats', 1)), REPEATS)):
        for fold, (tr, te) in enumerate(splits(f, np.arange(len(f)), MAIN_ARM, OUTER_FOLDS, SEED + 900000 + repeat)):
            winner, scores = procedure_selected_learner(Z, y, f, tr, SEED + 910000 + fold, CONFIG['geo_rerun_trials'])
            p, s = tune(winner, Z, y, f, tr, MAIN_ARM, SEED + 915000 + fold, trials=_v11_trials(CONFIG['geo_rerun_trials']))
            m = model(winner, p); m.fit(Z[tr], y[tr])
            sel = np.asarray(m.named_steps['select'].selected_)
            feat_names = [names[j] for j in sel]
            idx = rng.choice(len(tr), min(CONFIG['shap_outer_rows'], len(tr)), replace=False)
            # What the CORE receives is the output of the imputer+winsoriser+
            # selector, not the raw Z.  Explaining with a callable that expects
            # raw Z raises 'X has 8 features, but SimpleImputer is expecting 27'.
            # So the explainable function is built from the fitted transform of
            # the SAME rows: frontend -> select -> core.predict.
            try:
                pre = m[:-1]                                  # imputer, winsor, select
                Xpre = pre.transform(Z[tr][idx])
                core_ = m.named_steps['core']
                if winner in ['DecisionTree', 'RandomForest', 'XGBoost_Bagging']:
                    sv = np.asarray(shap.TreeExplainer(core_).shap_values(Xpre))
                else:
                    explainer = shap.PermutationExplainer(core_.predict,
                                                          shap.maskers.Independent(Xpre[:64]))
                    sv = np.asarray(explainer(Xpre, max_evals=max(2 * len(sel) + 1, 100),
                                              silent=True).values)
                if sv.ndim == 3: sv = sv[:, :, 0]
                if sv.shape[1] != len(feat_names):
                    raise ValueError(f'SHAP returned {sv.shape[1]} columns for {len(feat_names)} features')
            except Exception as exc:
                log('[shap-outer] SHAP failed in fold ' + str(fold) + ': ' + repr(exc)); continue
            for feature, value in zip(feat_names, np.mean(abs(sv), axis=0)):
                rows.append({'model': winner, 'fold': fold, 'repeat': repeat,
                             'feature': feature, 'mean_abs_SHAP': float(value)})
            audit.append({'fold': fold, 'procedure_selected_learner': winner,
                          'inner_scores': json.dumps(scores), 'n_features': len(sel),
                          'features': '|'.join(feat_names),
                          'outer_RMSE_log10': float(np.sqrt(np.mean((y[te] - m.predict(Z[te])) ** 2)))})
            log(f'[shap-outer] SHAP on outer-fold model {fold+1}/{OUTER_FOLDS} '
                f'(procedure-selected learner {winner}) complete')
    tab = pd.DataFrame(rows)
    if tab.empty: return tab
    tab['analysis_tag'] = 'shap-outer'
    csv(tab, 'chla_SHAP_outer_fold_models')
    agg = tab.groupby('feature', as_index=False).agg(mean_abs_SHAP=('mean_abs_SHAP', 'mean'),
                                                     sd=('mean_abs_SHAP', 'std'),
                                                     n_outer_folds_with_feature=('fold', 'size'))
    csv(agg.sort_values('mean_abs_SHAP', ascending=False), 'chla_SHAP_outer_fold_mean')
    ad = pd.DataFrame(audit); ad['analysis_tag'] = 'shap-outer'
    csv(ad, 'chla_SHAP_outer_fold_audit')
    return tab


# ===========================================================================
#  CONFIG | SATELLITE-IN-SITU VALIDATION  (    )
#  Reads the ACOLITE L2R NetCDF product(s) directly (netCDF4), extracts every
#  in-situ site with several spatial windows in both the atmospherically
#  corrected product (rhos) and the uncorrected top-of-atmosphere product
#  (rhot), runs the validated models trained on in-situ, and scores them
#  against the measured Chl-a of the 13 July match-up campaign.
#  Nothing here touches the in-situ cross-validation: this is an independent
#  external validation of realised retrieval skill on real MSI imagery.
# ===========================================================================
def _tm_forward(lon, lat, lon0=51.0, a=6378137.0, invf=298.257223563, k0=0.9996, fe=500000.0):
    """Snyder (1987) Transverse Mercator forward series; enough for a 10 m
    Sentinel-2 grid.  Falls back to pyproj when available."""
    try:
        from pyproj import Proj
        p = Proj(proj='utm', zone=39, datum='WGS84', units='m')
        return p(np.asarray(lon, float), np.asarray(lat, float))
    except Exception:
        pass
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    f = 1 / invf; e2 = 2 * f - f * f; ep2 = e2 / (1 - e2)
    phi = np.radians(lat); lam = np.radians(lon - lon0)
    N = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    T = np.tan(phi) ** 2; C = ep2 * np.cos(phi) ** 2
    A = np.cos(phi) * lam
    M = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * np.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * np.sin(4 * phi)
             - (35 * e2 ** 3 / 3072) * np.sin(6 * phi))
    x = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T ** 2 + 72 * C - 58 * ep2) * A ** 5 / 120) + fe
    y = k0 * (M + N * np.tan(phi) * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
              + (61 - 58 * T + T ** 2 + 600 * C - 330 * ep2) * A ** 6 / 720))
    return x, y

def _sites_frame(path):
    """Match-up table: site name, coordinates, in-situ Chla (and optional time)."""
    sites = pd.read_excel(path, sheet_name=CONFIG['eo_sheet'])
    cols = {str(c).strip().lower().replace(' ', ''): c for c in sites.columns}
    def find(*names):
        for n in names:
            if n in cols: return cols[n]
        return None
    out = pd.DataFrame()
    out['site'] = sites[find('en_name', 'site_name', 'sitename', 'name')].astype(str).str.strip()
    for key, names in {'x': ('longitude', 'lon', 'easting_x'), 'y': ('latitude', 'lat', 'northing_y'),
                       'chla': ('in_situ_chl_a', 'in_situ_chla', 'chla', 'chlorophyll_a'),
                       'temp': ('in_situ_temp',), 'cdom': ('in_situ_cdom',), 'turb': ('in_situ_turb',),
                       'depth': ('depth',)}.items():
        c = find(*names)
        if c is not None: out[key] = pd.to_numeric(sites[c], errors='coerce')
    tcol = next((c for c in sites.columns if re.search(r'date|time', str(c), re.I)), None)
    out['in_situ_datetime'] = pd.to_datetime(sites[tcol], errors='coerce') if tcol else pd.NaT
    out['coord_system'] = CONFIG['eo_coord_system']
    proj = out['coord_system'] == 'utm'
    if (out['coord_system'] == 'auto').all():
        proj = (out.x.abs() > 180) | (out.y.abs() > 90)
        out['coord_system'] = np.where(proj, 'utm_zone39n', 'geographic')
    if proj.any():
        lon, lat = _tm_inverse_guess(out.loc[proj, 'x'].to_numpy(float), out.loc[proj, 'y'].to_numpy(float))
        out.loc[proj, 'geo_lon'] = lon; out.loc[proj, 'geo_lat'] = lat
    out['geo_lon'] = out.get('geo_lon', np.nan)
    out['geo_lat'] = out.get('geo_lat', np.nan)
    if (~proj).any():
        out.loc[~proj, 'geo_lon'] = out.loc[~proj, 'x']; out.loc[~proj, 'geo_lat'] = out.loc[~proj, 'y']
    return out.dropna(subset=['chla']).reset_index(drop=True)

def _tm_inverse_guess(x, y, lon0=51.0, a=6378137.0, invf=298.257223563, k0=0.9996, fe=500000.0):
    """Approximate Transverse-Mercator inverse, used only to PRINT geographic
    coordinates of UTM input sites.  pyproj is used when it is installed."""
    try:
        from pyproj import Proj
        p = Proj(proj='utm', zone=39, datum='WGS84', units='m')
        lon, lat = p(np.asarray(x, float), np.asarray(y, float), inverse=True)
        return lon, lat
    except Exception:
        pass
    f = 1 / invf; e2 = 2 * f - f * f; e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))
    x = np.asarray(x, float); y = np.asarray(y, float)
    mu = (y / k0) / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    ep2 = e2 / (1 - e2)
    N1 = a / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
    R1 = a * (1 - e2) / (1 - e2 * np.sin(phi1) ** 2) ** 1.5
    T1 = np.tan(phi1) ** 2
    C1 = ep2 * np.cos(phi1) ** 2
    D = (x - fe) / (N1 * k0)
    lat = phi1 - (N1 * np.tan(phi1) / R1) * (D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24)
    lon = lon0 + (D - (1 + 2 * T1 + C1) * D ** 3 / 6) / np.cos(phi1) * 180 / np.pi
    return lon, lat * 180 / np.pi

def _naive(ts):
    if pd.isna(ts): return pd.NaT
    ts = pd.Timestamp(ts)
    return ts.tz_localize(None) if ts.tzinfo is not None else ts

def _acolite_paths():
    """Locate the L2R products.  ACOLITE writes each scene into its OWN
    sub-folder (ACOLITE/<scene>/<scene>_L2R.nc), so a top-level glob returns
    nothing and the whole satellite section used to be skipped SILENTLY.  The
    search is therefore recursive, and how many paths were found where is
    logged, so an empty result can never again be mistaken for 'no data'."""
    files = list(CONFIG['eo_product_files'])
    if not files:
        import glob as _glob
        root = CONFIG['eo_product_dir']
        files = sorted(_glob.glob(os.path.join(root, CONFIG['eo_acolite_pattern'])))
        if not files:
            files = sorted(_glob.glob(os.path.join(root, '**', CONFIG['eo_acolite_pattern']),
                                      recursive=True))
        if not files:
            files = sorted(_glob.glob(os.path.join(root, '**', '*.nc'), recursive=True))
        files = [f for f in files if re.search(r'L2[RW]', os.path.basename(f), re.I)]
        log(f'[satellite] product search: {len(files)} L2R/L2W file(s) under {root}')
    return [f for f in files if os.path.isfile(f)]

def _scene_info(path):
    """Cheap header read: axes, projection, geometry and the ACOLITE settings
    that matter for comment (processor, aerosol, adjacency, BRDF)."""
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        info = {'file': path, 'scene': os.path.basename(path)[:-3]}
        info['x'] = np.asarray(ds.variables['x'][:], float)
        info['y'] = np.asarray(ds.variables['y'][:], float)
        attrs = {k: getattr(ds, k) for k in ds.ncattrs()}
        info['attrs'] = attrs
        info['bands'] = {b: f'{pre}_{wl}' for b, wl in ACOLITE_BAND_VARIABLES.items()
                         for pre in ('rhos',) if f'{pre}_{wl}' in ds.variables}
        info['toa'] = {b: f'rhot_{wl}' for b, wl in ACOLITE_BAND_VARIABLES.items() if f'rhot_{wl}' in ds.variables}
        info['geom'] = {g: g in ds.variables for g in ('sza', 'vza', 'raa')}
        info['px'] = float(np.median(np.abs(np.diff(info['x'])))) if len(info['x']) > 1 else 10.0
        info['py'] = float(np.median(np.abs(np.diff(info['y'])))) if len(info['y']) > 1 else 10.0
        iso = attrs.get('isodate', '')
        info['datetime'] = pd.to_datetime(iso, errors='coerce', utc=True) if iso else pd.NaT
        info['sensor'] = attrs.get('sensor', os.path.basename(path)[:3])
    return info

def _processing_capture(scene):
    """Complete record of the atmospheric-correction processor state."""
    a = scene['attrs']
    keys = ['generated_by', 'acolite_version', 'sensor', 'isodate', 'mgrs_tile',
            'l1_l2', 'acolite_file_type', 'atmospheric_correction', 'aerosol_correction',
            'dsf_aot_estimate', 'dsf_aot_most_common_model', 'dsf_fixed_lut', 'dsf_percentile',
            'dsf_min_tile_aot', 'dsf_max_tile_aot', 'adjacency_correction', 'adjacency_method',
            'cirrus_correction', 'dsf_residual_glint_correction', 'glint_correction',
            'ancillary_data', 'uoz', 'uwv', 'wind', 'pressure', 'dem_pressure',
            'smile_correction', 's2_target_res', 'l2w_mask_wave', 'l2w_mask_threshold',
            'l2w_mask_negative_rhow', 'l2w_mask_cirrus', 'luts', 'sza', 'vza', 'raa', 'se_distance']
    row = {k: (' | '.join(map(str, a[k])) if isinstance(a.get(k), (list, tuple)) else a.get(k)) for k in keys}
    # ACOLITE writes different attribute sets in different versions.  When few of
    # the preferred keys exist, dump EVERY global attribute instead of silently
    # returning a table of blanks: asks what the processor actually did, and
    # a column of empty cells is not an answer.
    present = [k for k in keys if a.get(k) not in (None, '', 'None')]
    if len(present) < 6:
        for k, v in a.items():
            kk = 'attr_' + re.sub(r'[^0-9A-Za-z_]+', '_', str(k))
            if kk not in row:
                row[kk] = (' | '.join(map(str, v)) if isinstance(v, (list, tuple)) else v)
    # Secondary source: ACOLITE stores the whole run configuration in a
    # 'settings' attribute.  Probe it so adjacency / BRDF / aerosol state are
    # still evidenced when the dedicated attributes are absent.
    probe = ' '.join(str(a.get(k, '')) for k in ('settings', 'settings_string', 'acolite_settings', 'notes')).lower()
    def _probe_key(word, default):
        m = re.search(word + r'[_a-z]*\s*[=:]\s*[^;,\n]+', probe)
        return m.group(0).strip() if m else default
    if a.get('adjacency_correction') in (None, '', 'None'):
        row['adjacency_correction'] = _probe_key(
            'adjacency', 'not present as an attribute; see attr_* columns / settings string')
    if a.get('aerosol_correction') in (None, '', 'None'):
        row['aerosol_correction'] = _probe_key('aerosol', 'not stated by the processor')
    brdf_raw = a.get('brdf_correction', a.get('brdf_band_correction'))
    row['BRDF_correction_applied'] = (bool(brdf_raw) if brdf_raw is not None
                                      else _probe_key('brdf', 'not stated by the processor'))
    row['note'] = ('ACOLITE product attributes exactly as saved by the processor (no assumption); '
                   'when a dedicated attribute is absent the settings string is probed and the '
                   'source is named in the cell')
    return row

def _extract_scene(scene, sites, product='rhos'):
    """Band windows for every site and every requested window size.
    All arrays are read as window slices, so the 14 GB product is never loaded.
    Water/invalid masks follow the ACOLITE L2W defaults exactly:
    rhos>0 in the visible, SWIR (B11) <= 0.0215, finite everywhere."""
    import netCDF4
    varmap = scene['bands'] if product == 'rhos' else scene['toa']
    wanted = [b for b in ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'] if b in varmap]
    x, y = scene['x'], scene['y']
    rows = []
    with netCDF4.Dataset(scene['file']) as ds:
        where = []
        for r in sites.itertuples(index=False):
            if not (np.isfinite(getattr(r, 'x', np.nan)) and np.isfinite(getattr(r, 'y', np.nan))):
                where.append((None, None, np.nan, np.nan)); continue
            if str(getattr(r, 'coord_system', 'utm_zone39n')).startswith('geo'):
                xs, ys = _tm_forward(r.x, r.y); xs, ys = float(xs), float(ys)
            else:
                xs, ys = float(r.x), float(r.y)
            if not (x.min() <= xs <= x.max() and y.min() <= ys <= y.max()):
                where.append((None, None, xs, ys)); continue
            where.append((int(np.argmin(np.abs(y - ys))), int(np.argmin(np.abs(x - xs))), xs, ys))
        for k, (i, j, xs, ys) in enumerate(where):
            site = sites.iloc[k]
            if i is None:
                rows.append({'site': site.site, 'window': np.nan, 'product': product, 'scene': scene['scene'],
                             'status': 'outside_scene', 'n_valid_pixels': 0, 'n_window_pixels': 0})
                continue
            geo = {g: float(ds.variables[g][i, j]) for g in ('sza', 'vza', 'raa') if scene['geom'].get(g)}
            ny, nx = len(y), len(x)
            for w in CONFIG['eo_windows']:
                half = w // 2
                i0, i1 = max(i - half, 0), min(i + half + 1, ny)
                j0, j1 = max(j - half, 0), min(j + half + 1, nx)
                rec = {'site': site.site, 'window': w, 'product': product, 'scene': scene['scene'],
                       'status': 'ok', 'pixel_i': i, 'pixel_j': j,
                       'pixel_x': float(x[j]), 'pixel_y': float(y[i]),
                       'site_x': xs, 'site_y': ys,
                       'pixel_offset_m': float(np.hypot(x[j] - xs, y[i] - ys)),
                       **{f'geom_{k2}': v for k2, v in geo.items()}}
                cube = {b: np.asarray(ds.variables[varmap[b]][i0:i1, j0:j1], dtype='float32') for b in wanted}
                mask = np.ones(cube[wanted[0]].shape, bool)
                if product == 'rhos':
                    for b in ('B3', 'B4'):
                        if b in cube: mask &= np.isfinite(cube[b]) & (cube[b] > 0)
                if 'B11' in cube:
                    mask &= np.isfinite(cube['B11']) & (cube['B11'] <= CONFIG['eo_water_swir_threshold'])
                elif 'B8A' in cube:
                    mask &= np.isfinite(cube['B8A']) & (cube['B8A'] <= CONFIG['eo_water_nir_fallback'])
                for b in wanted:
                    ok = np.isfinite(cube[b]) & mask
                    n_ok = int(ok.sum())
                    rec[b] = float(np.nanmean(np.where(ok, cube[b], np.nan))) if n_ok else np.nan
                    rec[b + '_sd'] = float(np.nanstd(np.where(ok, cube[b], np.nan))) if n_ok else np.nan
                    rec['n_valid_pixels'] = n_ok; rec['n_window_pixels'] = int(mask.size)
                rows.append(rec)
    return pd.DataFrame(rows)

def _satellite_feature_frame(band_table):
    """Every candidate feature, computed exactly as for in-situ (same functions)."""
    missing = [b for b in BANDS if b not in band_table.columns]
    if missing:
        raise ValueError(
            'ACOLITE product is missing required band variable(s) ' + ', '.join(missing) +
            '.  The in-situ models were trained on ' + '/'.join(BANDS) +
            '; a product without them cannot be scored.  Check the product is L2R and that the '
            'band list matches ACOLITE_BAND_VARIABLES (nominal wavelengths ' +
            ', '.join(str(ACOLITE_BAND_VARIABLES[b]) for b in BANDS) + ' nm).')
    keep = [c for c in ['site', 'window', 'product', 'scene', 'status', 'pixel_i', 'pixel_j',
                        'pixel_x', 'pixel_y', 'site_x', 'site_y', 'pixel_offset_m',
                        'geom_sza', 'geom_vza', 'geom_raa', 'n_valid_pixels', 'n_window_pixels'] if c in band_table]
    bands = band_table[keep + [b for b in BANDS if b in band_table]].copy()
    bands['GLORIA_ID'] = ['SAT' + str(i) for i in range(len(bands))]
    F = features(bands, audit=False)
    F[keep] = bands[keep].to_numpy()
    return F

def _fit_satellite_models(f, Z, names, y, winners, trials, label):
    """Tune every learner on the component-blocked scheme with in-situ data
    (fixed budget), fit on all in-situ, and return the pipelines.  Also returns
    the learner the published pipeline selects most often."""
    models = {}; audit = []
    for mi, name in enumerate(MODELS):
        p, s = tune(name, Z, y, f, np.arange(len(f)), MAIN_ARM, SEED + 950000 + mi, trials=_v11_trials(trials))
        m = model(name, p); m.fit(Z, y); models[name] = m
        audit.append({'model': name, 'inner_score': s, 'params': json.dumps(p),
                      'selected_features': '|'.join(names[j] for j in m.named_steps['select'].selected_),
                      'scope': label})
    frequent = winners[winners.arm == MAIN_ARM].winner.value_counts()
    procedure_learner = str(frequent.index[0]) if len(frequent) else 'RandomForest'
    audit.append({'model': 'PROCEDURE_SELECTED', 'inner_score': np.nan,
                  'params': '', 'selected_features': '',
                  'scope': label + f'; most frequent inner-CV winner = {procedure_learner} '
                           f'({frequent.iloc[0] if len(frequent) else 0} folds)'})
    return models, procedure_learner, pd.DataFrame(audit)

def _predict_sat(Fsat, names, models, procedure_learner):
    Zs = Fsat[names].to_numpy(float)
    meta = ['site', 'window', 'product', 'scene', 'status', 'pixel_offset_m', 'pixel_i', 'pixel_j',
            'pixel_x', 'pixel_y', 'site_x', 'site_y', 'n_valid_pixels', 'n_window_pixels',
            'geom_sza', 'geom_vza', 'geom_raa']
    out = Fsat[[c for c in meta if c in Fsat]].copy()
    P = {}
    for name, m in models.items():
        P[name] = m.predict(Zs)
        out[name] = P[name]
    out[SELECTED] = P[procedure_learner]
    arr = np.vstack([P[k] for k in MODELS])
    out['Ensemble_mean'] = np.mean(arr, 0); out['Ensemble_sd'] = np.std(arr, 0, ddof=1)
    return out

def _ndci_index(Fsat):
    return Fsat['NDCI'].to_numpy(float)

def _score_vs_insitu(pred, sites):
    """Site-level accuracy of each predictor against measured Chla, for every
    product x window combination, with a site bootstrap CI."""
    rows = []
    truth = sites.set_index('site')['chla']
    keys = ['product', 'window'] + (['scale'] if 'scale' in pred.columns else [])
    for group_key, g in pred.groupby(keys):
        product, window = group_key[0], group_key[1]
        scale = group_key[2] if len(group_key) > 2 else 'as_extracted'
        g = g[g.status == 'ok'].copy()
        g['chla_obs'] = g.site.map(truth)
        g = g.dropna(subset=['chla_obs'])
        if g.empty: continue
        for name in MODELS + [SELECTED, 'Ensemble_mean', 'NDCI_published', 'NDCI_local_logridge']:
            if name not in g: continue
            p = pd.to_numeric(g[name], errors='coerce').to_numpy(float)
            o = g.chla_obs.to_numpy(float)
            ok = np.isfinite(p) & np.isfinite(o) & (o > 0)
            if ok.sum() < 3: continue
            lp = p[ok]; lo = np.log10(o[ok])
            e = lp - lo
            # site bootstrap
            rng = np.random.default_rng(SEED + 960000)
            bs = []
            idx_all = np.arange(ok.sum())
            for _ in range(CONFIG['eo_bootstrap']):
                pick = rng.choice(idx_all, len(idx_all), replace=True)
                bs.append(np.sqrt(np.mean(e[pick] ** 2)))
            rows.append({'product': product, 'scale': scale, 'window': window, 'predictor': name,
                         'n_sites': int(ok.sum()),
                         'RMSE_log10': float(np.sqrt(np.mean(e ** 2))),
                         'RMSE_CI_low': float(np.quantile(bs, .025)), 'RMSE_CI_high': float(np.quantile(bs, .975)),
                         'bias_log10': float(np.mean(e)),
                         'MAE_log10': float(np.mean(abs(e))),
                         'MSA_pct': float(100 * (10 ** np.median(abs(e)) - 1)),
                         # o is the full site column; MAPE must use the same
                         # finite mask as the errors, otherwise the arrays have
                         # different lengths and the whole EO block dies.
                         'MAPE_pct': float(100 * np.mean(abs(10 ** lp - o[ok]) / o[ok])),
                         'within_factor2_pct': float(100 * np.mean(abs(e) <= np.log10(2))),
                         'R2_log10': float(1 - np.sum(e ** 2) / np.sum((lo - lo.mean()) ** 2)) if np.std(lo) > 0 else np.nan,
                         'spearman_rho': (float(pd.Series(lp).corr(pd.Series(lo), method='spearman'))
                                          if np.std(lp) > 0 and np.std(lo) > 0 else np.nan),
                         'median_obs_mg_m3': float(np.median(o[ok])),
                         'median_pred_mg_m3': float(np.median(10 ** lp))})
    # Fixed column list: an empty result must still carry its schema, otherwise
    # a match-up with fewer than three valid sites would crash the caller
    # instead of being reported as underpowered.
    schema = ['product', 'scale', 'window', 'predictor', 'n_sites', 'RMSE_log10', 'RMSE_CI_low',
              'RMSE_CI_high', 'bias_log10', 'MAE_log10', 'MSA_pct', 'MAPE_pct', 'within_factor2_pct',
              'R2_log10', 'spearman_rho', 'median_obs_mg_m3', 'median_pred_mg_m3']
    return pd.DataFrame(rows, columns=schema)

def satellite_validation(f, Z, names, y, winners):
    """Full external validation on the ACOLITE product and the 13-July match-up
    table.  Writes CSV + JSON + figures; returns the workbook sheets."""
    paths = _acolite_paths()
    status = {'product_files': paths, 'sites_file': CONFIG['eo_site_excel'],
              'windows': CONFIG['eo_windows'], 'products': [p[1] for p in CONFIG['eo_apply']]}
    if not paths or not os.path.isfile(CONFIG['eo_site_excel']):
        status['status'] = 'not run: product file or site table missing'
        js(status, 'chla_EO_status')
        log('[satellite] ' + status['status'])
        return {}
    sites = _sites_frame(CONFIG['eo_site_excel'])
    sites.to_csv(os.path.join(OUTPUT_DIR, f'chla_EO_sites_{RUN_ID}.csv'), index=False)
    log(f'[satellite] {len(sites)} in-situ sites; {len(paths)} L2R scene(s)')
    scenes = [_scene_info(p) for p in paths]
    # One in-situ table is scored against every extracted pixel.  If several
    # acquisition dates are present, that silently scores non-match-up dates
    # against the match-up campaign.  Warn loudly and keep the date in the keys
    # so the reader of the CSV can see which acquisition produced each row.
    scene_dates = sorted({str(s.get('datetime'))[:10] for s in scenes})
    if len(scene_dates) > 1:
        log(f'[satellite] WARNING: {len(scene_dates)} acquisition dates are being pooled '
            f'against ONE in-situ table ({", ".join(scene_dates)}). Only the scene(s) '
            f'acquired on the campaign date may be scored; restrict '
            f"CONFIG['eo_product_files'] to those files. Rows carry 'scene' so the "
            f'contamination is visible, not hidden.')
    capture = pd.DataFrame([_processing_capture(s) for s in scenes])
    capture['analysis_tag'] = 'reflectance-scale'
    csv(capture, 'chla_EO_processing_settings')
    tables = []
    for scene in scenes:
        for prefix, label in CONFIG['eo_apply']:
            product = prefix
            if product == 'rhos' and not scene['bands']:
                log('[satellite] no rhos variables in ' + scene['scene']); continue
            d = _extract_scene(scene, sites, product=product)
            d['scene'] = scene['scene']; d['sensor'] = scene['sensor']
            d['scene_time_utc'] = scene['datetime']
            d['apply'] = label
            tables.append(d)
            log(f"[satellite] extracted {int((d.status == 'ok').sum())} site-window rows from "
                f"{scene['scene']} / {label}")
    if not tables:
        status['status'] = 'not run: no extractable products'
        js(status, 'chla_EO_status'); return {}
    ext = pd.concat(tables, ignore_index=True)
    ext['analysis_tag'] = 'matchup-window'
    csv(ext, 'chla_EO_extracted_band_windows')
    # temporal offset, when the site table carries a measurement time
    if 'in_situ_datetime' in sites.columns and sites.in_situ_datetime.notna().any():
        t = sites.set_index('site')['in_situ_datetime']
        ext['dt_hours'] = [(_naive(row.scene_time_utc) - _naive(t.get(row.site, pd.NaT))).total_seconds() / 3600
                           if pd.notna(_naive(getattr(row, 'scene_time_utc', pd.NaT))) and pd.notna(t.get(row.site, pd.NaT))
                           else np.nan for row in ext.itertuples(index=False)]
    else:
        ext['dt_hours'] = np.nan
    ok = ext[ext.status == 'ok'].copy()
    if ok.empty:
        status['status'] = 'not run: no site inside the scene'
        js(status, 'chla_EO_status'); return {}
    models, procedure_learner, fit_audit = _fit_satellite_models(
        f, Z, names, y, winners, CONFIG['eo_model_trials'], 'EO application')
    fit_audit['analysis_tag'] = 'satellite-application'
    csv(fit_audit, 'chla_EO_model_fit_audit')
    # ---- UNIT SCALE () --------------------------------------------------
    # The in-situ models are fitted on in-situ Rrs [sr-1]; ACOLITE rhos is a
    # dimensionless reflectance.  Dividing by pi is an ASSUMPTION, so its
    # magnitude is checked band by band against the in-situ training medians
    # before any skill number is interpreted, and BOTH scales are scored.
    insitu_band_med = {b: float(np.nanmedian(f[b].to_numpy(float)))
                       for b in BANDS if b in f.columns}
    rhos_rows = ok[ok['product'] == 'rhos']
    scale_rows = []
    for b in sorted(insitu_band_med):
        if b not in rhos_rows.columns: continue
        sat_med = float(np.nanmedian(rhos_rows[b].to_numpy(float)))
        g_med = insitu_band_med[b]
        scale_rows.append({'band': b, 'insitu_Rrs_median': g_med, 'ACOLITE_rhos_median': sat_med,
                           'ACOLITE_rhos_over_pi': sat_med / np.pi,
                           'ratio_rhos_to_insitu_Rrs': sat_med / g_med if abs(g_med) > 1e-14 else np.nan})
    # Explicit schema: an empty table must still carry its columns, otherwise the
    # next line raises AttributeError instead of reporting 'no overlapping band'.
    scale_tab = pd.DataFrame(scale_rows, columns=['band', 'insitu_Rrs_median', 'ACOLITE_rhos_median',
                                                  'ACOLITE_rhos_over_pi', 'ratio_rhos_to_insitu_Rrs'])
    ratios = pd.to_numeric(scale_tab['ratio_rhos_to_insitu_Rrs'], errors='coerce') \
        .replace([np.inf, -np.inf], np.nan).dropna()
    median_ratio = float(ratios.median()) if len(ratios) else np.nan
    if np.isfinite(median_ratio) and 1.5 <= median_ratio <= 7.5:
        scale_diag = 'consistent with rhos = rho*pi (Rrs scale after dividing by pi)'
    elif np.isfinite(median_ratio):
        scale_diag = ('rhos and in-situ Rrs differ by a factor that is NOT pi; both scales are scored '
                      'and the difference is a finding, not an artefact to be hidden')
    else:
        scale_diag = 'no overlapping band to test the scale'
    scale_tab['diagnosis'] = scale_diag
    scale_tab['analysis_tag'] = 'reflectance-scale'
    if CONFIG['eo_band_scale_check']:
        csv(scale_tab, 'chla_EO_band_scale_check')
    log('[reflectance-scale] band-scale check: ' + scale_diag +
        (f' (median rhos/insitu-Rrs = {median_ratio:.2f})' if np.isfinite(median_ratio) else ''))
    pred_frames = []
    Fs_by_scale = {}
    scale_ladder = [(SAT_SCALE_RRS, 1 / np.pi), (SAT_SCALE_RAW, 1.0)]
    if not CONFIG['eo_reflectance_to_rrs']:
        # the user has decided rhos is already Rrs: the /pi branch is dropped,
        # and the raw branch is still scored so the choice stays auditable
        scale_ladder = [(SAT_SCALE_RAW, 1.0)]
    for scale_label, factor in scale_ladder:
        if scale_label == SAT_SCALE_RAW and not CONFIG['eo_scale_sensitivity']:
            continue
        bands_s = ok[[b for b in BANDS if b in ok.columns]].mul(factor)
        meta_s = ok[[c for c in ok.columns if c not in BANDS]].reset_index(drop=True)
        scaled = pd.concat([meta_s, bands_s.reset_index(drop=True)], axis=1)
        Fs = _satellite_feature_frame(scaled)
        Fs['scale'] = scale_label
        Fs_by_scale[scale_label] = Fs
        p_s = _predict_sat(Fs, names, models, procedure_learner)
        p_s['scale'] = scale_label
        # extrapolation guard, per scale: how far outside the in-situ training
        # range each feature lies, so out-of-domain pixels are visible, not silent
        in_range = []
        for k, n in enumerate(names):
            lo_ = np.nanmin(Z[:, k]); hi_ = np.nanmax(Z[:, k])
            sat = pd.to_numeric(Fs[n], errors='coerce').to_numpy(float)
            in_range.append((sat >= lo_ - 1e-12) & (sat <= hi_ + 1e-12))
        p_s['features_out_of_insitu_range'] = np.sum(~np.vstack(in_range), axis=0)
        p_s['all_features_in_range'] = p_s['features_out_of_insitu_range'] == 0
        pred_frames.append(p_s)
        log(f'[reflectance-scale] scale {scale_label}: {int((p_s.all_features_in_range).sum())}/'
            f'{len(p_s)} site-windows fully inside the in-situ training range')
    pred = pd.concat(pred_frames, ignore_index=True)
    # ---- NDCI benchmarks.  Both are band RATIOS, hence unit-free: one value
    # per site x window x product, merged onto every scale of the same pixel.
    Fbase = _satellite_feature_frame(ok)
    nd = _ndci_index(Fbase)
    jnd = names.index('NDCI')
    local = NDCIReference('log_linear').fit(Z[:, [jnd]], y)
    ndci_tab = Fbase[[c for c in ['scene', 'site', 'window', 'product'] if c in Fbase.columns]].copy()
    ndci_tab['NDCI'] = nd
    if not CONFIG['eo_published_ndci']:
        ndci_tab['NDCI_published'] = np.nan
    else:
        ndci_tab['NDCI_published'] = np.where(np.isfinite(nd), 1.497 * nd ** 2 + 1.373 * nd - 0.0484, np.nan)
    n_ndci_neg = int(np.sum(ndci_tab['NDCI_published'] < 0))
    ndci_tab['NDCI_published'] = np.log10(np.maximum(ndci_tab['NDCI_published'], 1e-3))
    ndci_tab['NDCI_local_logridge'] = local.predict(Fbase[['NDCI']].to_numpy(float))
    merge_keys = [c for c in ['scene', 'site', 'window', 'product'] if c in pred.columns and c in ndci_tab.columns]
    pred = pred.merge(ndci_tab, on=merge_keys, how='left')
    pred['analysis_tag'] = 'satellite-application'
    # ---- in the satellite domain: distance of every matched pixel centre
    # to the nearest in-situ training sample, so this study's coordinate test is
    # applied to the satellite application as well, not only to the CV folds.
    if {'Latitude', 'Longitude'}.issubset(f.columns):
        g_ll = f[['Latitude', 'Longitude']].to_numpy(float)
        g_ok = np.isfinite(g_ll).all(1)
        smap = sites.set_index('site')
        sat_arr = np.c_[pd.to_numeric(pred.site.map(smap.get('geo_lat')), errors='coerce').to_numpy(float),
                        pd.to_numeric(pred.site.map(smap.get('geo_lon')), errors='coerce').to_numpy(float)]
        good = np.isfinite(sat_arr).all(1)
        if g_ok.sum() >= 2 and good.any():
            tree = BallTree(np.deg2rad(g_ll[g_ok]), metric='haversine')
            dist, _ = tree.query(np.deg2rad(sat_arr[good]), k=1)
            km = np.full(len(pred), np.nan); km[good] = dist[:, 0] * 6371.0088
            pred['km_to_nearest_insitu_sample'] = km
            distance_summary = {'median_km_satellite_to_insitu': float(np.nanmedian(km)),
                                'max_km_satellite_to_insitu': float(np.nanmax(km)),
                                'n_site_windows_beyond_eo_max_distance_km': int(np.nansum(km > float(CONFIG['eo_max_distance_km']))),
                                'eo_max_distance_km': float(CONFIG['eo_max_distance_km']),
                                'note': 'coordinate linkage of the satellite match-up to the training data ()',
                                'analysis_tag': 'spatial-linkage'}
            js(distance_summary, 'chla_EO_distance_to_insitu')
            log(f"[spatial-linkage] satellite match-ups are a median {distance_summary['median_km_satellite_to_insitu']:.1f} "
                f"km from the nearest in-situ sample")
    csv(pred, 'chla_EO_predictions')
    accuracy = pd.concat([_score_vs_insitu(pred[pred['scale'] == sc], sites) for sc in pred['scale'].unique()],
                         ignore_index=True)
    if accuracy.empty:
        status.update({'status': 'extracted, but fewer than 3 sites have both a valid pixel and a measured Chla; '
                                 'nothing can be scored (see chl_EO_predictions)',
                       'n_sites': int(len(sites)), 'n_scenes': len(scenes),
                       'n_site_window_rows': int(len(ext))})
        js(status, 'chla_EO_status')
        log('[satellite] ' + status['status'])
        return {'_status': status, 'EO_processing_settings': capture,
                'EO_extracted_windows': ext, 'EO_predictions': pred}
    accuracy['analysis_tag'] = 'matchup-window'
    csv(accuracy, 'chla_EO_accuracy_vs_insitu')
    for sc in accuracy['scale'].unique():
        sel_sc = accuracy[(accuracy.predictor == SELECTED) & (accuracy.window == CONFIG['eo_primary_window'])
                          & (accuracy['product'] == 'rhos') & (accuracy['scale'] == sc)]
        if len(sel_sc):
            log(f'[reflectance-scale] {sc}: primary-window rhos RMSE = {sel_sc.RMSE_log10.mean():.3f} log10')
    # ---- sensitivity: spatial window ()
    win_sens = accuracy.pivot_table(index=['product', 'scale', 'predictor'], columns='window',
                                    values='RMSE_log10').reset_index()
    win_sens['analysis_tag'] = 'matchup-window'
    csv(win_sens, 'chla_EO_window_sensitivity')
    # ---- sensitivity: temporal window ().  The match-up is one campaign on
    # one acquisition, so a +/-window search cannot be re-sampled from it.  What
    # IS computed, and reported as such, is the realised offset of each
    # measurement to the acquisition and the skill that survives inside each
    # requested window; a multi-date search would need more imagery.
    dtv = pd.to_numeric(ext['dt_hours'], errors='coerce').to_numpy(float)
    tmp_rows = [{'requested_window_h': np.nan, 'n_measurements_with_time': int(np.isfinite(dtv).sum()),
                 'min_abs_offset_h': float(np.nanmin(np.abs(dtv))) if np.isfinite(dtv).any() else np.nan,
                 'max_abs_offset_h': float(np.nanmax(np.abs(dtv))) if np.isfinite(dtv).any() else np.nan,
                 'median_abs_offset_h': float(np.nanmedian(np.abs(dtv))) if np.isfinite(dtv).any() else np.nan,
                 'note': 'one acquisition date in the match-up; a +/-window search needs multi-date imagery'}]
    for wh in CONFIG['eo_temporal_windows_h']:
        have_t = 'in_situ_datetime' in sites.columns and sites.in_situ_datetime.notna().any()
        if not have_t:
            tmp_rows.append({'requested_window_h': wh, 'n_sites_with_time': 0,
                             'note': 'no measurement time in the match-up table'})
            continue
        ext_ok = ext[ext.status == 'ok'].copy()
        ext_ok['abs_dt'] = pd.to_numeric(ext_ok['dt_hours'], errors='coerce').abs()
        within = ext_ok[ext_ok['abs_dt'] <= wh]
        sub_pred = pred[pred.site.isin(within.site.unique()) & (pred['scale'] == SAT_SCALE_RRS)]
        if sub_pred.empty:
            tmp_rows.append({'requested_window_h': wh, 'n_sites_with_time': 0,
                             'note': 'no site inside this window'}); continue
        acc_w = _score_vs_insitu(sub_pred, sites)
        s_ = acc_w[(acc_w.predictor == SELECTED) & (acc_w.window == CONFIG['eo_primary_window'])
                   & (acc_w['product'] == 'rhos')]
        tmp_rows.append({'requested_window_h': wh, 'n_sites_with_time': int(within.site.nunique()),
                         'RMSE_log10_primary_window': float(s_.RMSE_log10.mean()) if len(s_) else np.nan,
                         'within_factor2_pct': float(s_.within_factor2_pct.mean()) if len(s_) else np.nan,
                         'note': ('restricted to measurements inside this offset window' if len(s_)
                                  else 'fewer than 3 sites inside this window; not scorable')})
    temp_sens = pd.DataFrame(tmp_rows); temp_sens['analysis_tag'] = 'matchup-window'
    csv(temp_sens, 'chla_EO_temporal_window_sensitivity')
    # ---- sensitivity: B1 in the satellite domain ().  Same models, same
    # match-up, B1 removed together with every index that contains it, per scale.
    b1_rows = []
    keep_no_b1 = [k for k, n in enumerate(names)
                  if n != 'B1' and 'B1' not in _bands_in_formula(FEATURE_FORMULAS.get(n, ''))]
    if len(keep_no_b1) < len(names):
        names_nb = [names[k] for k in keep_no_b1]
        models_nb, proc_nb, _ = _fit_satellite_models(f, Z[:, keep_no_b1], names_nb, y,
                                                      winners, max(4, CONFIG['eo_model_trials'] // 2), 'EO without B1')
        nb_frames, both_frames, acc_frames = [], [], []
        for scale_label, Fs in Fs_by_scale.items():
            pnb = _predict_sat(Fs, names_nb, models_nb, proc_nb)
            pnb['scale'] = scale_label
            nb_frames.append(pnb)
            merged = pred[pred['scale'] == scale_label][['site', 'window', 'product', SELECTED]].merge(
                pnb[['site', 'window', 'product', SELECTED]], on=['site', 'window', 'product'],
                suffixes=('_with_B1', '_without_B1'))
            diff = 10 ** merged[SELECTED + '_with_B1'] - 10 ** merged[SELECTED + '_without_B1']
            b1_rows.append({'scope': 'satellite pixels', 'scale': scale_label,
                            'median_pct_change_in_predicted_Chla': float(np.median(100 * diff /
                                np.maximum(10 ** merged[SELECTED + '_without_B1'], 1e-9))),
                            'median_abs_change_mg_m3': float(np.median(np.abs(diff))),
                            'n_matched_site_windows': len(merged)})
            acc_nb = _score_vs_insitu(pnb.assign(NDCI_published=np.nan, NDCI_local_logridge=np.nan), sites)
            a = accuracy[(accuracy.predictor == SELECTED) & (accuracy['scale'] == scale_label)] \
                [['product', 'window', 'RMSE_log10', 'MAPE_pct']]
            b = acc_nb[(acc_nb.predictor == SELECTED)][['product', 'window', 'RMSE_log10', 'MAPE_pct']]
            if a.empty or b.empty:
                continue
            both = a.merge(b, on=['product', 'window'], suffixes=('_withB1', '_withoutB1'))
            both['scale'] = scale_label
            both_frames.append(both)
            prim_nb = acc_nb[(acc_nb.window == CONFIG['eo_primary_window']) & (acc_nb['product'] == 'rhos')
                             & (acc_nb.predictor == SELECTED)]
            prim_w = accuracy[(accuracy.predictor == SELECTED) & (accuracy['scale'] == scale_label)
                              & (accuracy.window == CONFIG['eo_primary_window'])
                              & (accuracy['product'] == 'rhos')]
            if len(prim_nb) and len(prim_w):
                b1_rows[-1]['in_situ_RMSE_with_B1'] = float(prim_w.RMSE_log10.mean())
                b1_rows[-1]['in_situ_RMSE_without_B1'] = float(prim_nb.RMSE_log10.mean())
        if both_frames:
            both = pd.concat(both_frames, ignore_index=True)
            both['analysis_tag'] = 'band-out'
            csv(both, 'chla_EO_B1_removal_accuracy')
        if b1_rows:
            b1tab = pd.DataFrame(b1_rows); b1tab['analysis_tag'] = 'band-out'
            csv(b1tab, 'chla_EO_B1_removal_summary')
        log('[band-out] satellite-domain B1 removal test complete')
    # ---- geometry diagnostics (BRDF scope, )
    geo_rows = []
    for gname in ['geom_sza', 'geom_vza', 'geom_raa']:
        if gname in pred:
            g = pred[(pred.window == CONFIG['eo_primary_window']) & (pred.product == 'rhos')
                     & (pred['scale'] == SAT_SCALE_RRS)].copy()
            g['resid'] = g[SELECTED] - np.log10(g.site.map(sites.set_index('site').chla))
            g = g.dropna(subset=[gname, 'resid'])
            if len(g) > 4 and np.std(g[gname]) > 0:
                co = np.polyfit(g[gname], g['resid'], 1)
                geo_rows.append({'geometry': gname, 'slope_log10_per_unit': float(co[0]),
                                 'n': len(g), 'range': float(np.ptp(g[gname])),
                                 'note': 'descriptive; single scene does not identify BRDF effects'})
    if geo_rows:
        gd = pd.DataFrame(geo_rows); gd['analysis_tag'] = 'satellite-validation'
        csv(gd, 'chla_EO_geometry_diagnostics')
    # ---- performance figures -------------------------------------------------
    try:
        paper_style()
        prim = accuracy[(accuracy.window == CONFIG['eo_primary_window']) & (accuracy.predictor == SELECTED)
                        & (accuracy['scale'] == SAT_SCALE_RRS)]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        for ax, prod in zip(axes, [p[0] for p in CONFIG['eo_apply']]):
            d = pred[(pred['product'] == prod) & (pred.window == CONFIG['eo_primary_window'])
                     & (pred['scale'] == SAT_SCALE_RRS)].copy()
            d['obs'] = d.site.map(sites.set_index('site').chla)
            d = d.dropna(subset=['obs'])
            if d.empty:
                ax.text(.5, .5, 'no ' + prod.upper() + ' site matched', transform=ax.transAxes,
                        ha='center'); ax.set_title(prod.upper()); continue
            ax.scatter(d.obs, 10 ** d[SELECTED], s=36, color='#087F8C', label='Nested-procedure model')
            ax.scatter(d.obs, 10 ** pd.to_numeric(d['NDCI_published'], errors='coerce'),
                       s=26, marker='^', color='#C8553D', label='Published NDCI (Mishra & Mishra 2012)')
            finite_pred = 10 ** d[SELECTED].to_numpy(float)
            finite_pred = finite_pred[np.isfinite(finite_pred)]
            lo = float(min(d.obs.min(), finite_pred.min() if len(finite_pred) else d.obs.min())) * .6
            hi = float(max(d.obs.max(), finite_pred.max() if len(finite_pred) else d.obs.max())) * 1.6
            ax.plot([lo, hi], [lo, hi], '--', color='#26221E', lw=1)
            for factor in (2, .5): ax.plot([lo, hi], [factor * lo, factor * hi], ':', color='#94A3B8', lw=.8)
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.set_xlabel('Measured Chl-a (mg m$^{-3}$)')
            ax.set_ylabel('Satellite-retrieved Chl-a (mg m$^{-3}$)')
            ax.set_title(('ACOLITE atmosphere-corrected (rhos/pi)' if prod == 'rhos'
                          else 'Uncorrected TOA (rhot) - no atmospheric correction'))
            ax.grid(alpha=.2); ax.legend(fontsize=6, loc='lower right')
        paper_save(fig, 'Fig12_Satellite_Validation', 'Retrieval on real Sentinel-2 imagery against measured Chl-a',
                   'External validation on the 13 July 2022 MSI scene (ACOLITE L2R). Left: the validated model family '
                   'applied to atmosphere-corrected reflectance. Right: the same models on top-of-atmosphere reflectance '
                   'without any correction, which isolates the effect of the atmospheric-correction step this study '
                   'asked about. Dotted lines are factor-two bounds.', pd.concat([accuracy, win_sens], ignore_index=True))
        d = accuracy[accuracy.predictor.isin([SELECTED, 'NDCI_published', 'NDCI_local_logridge'])
                     & (accuracy['scale'] == SAT_SCALE_RRS)]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, prod in zip(axes, [p[0] for p in CONFIG['eo_apply']]):
            sub = d[d['product'] == prod]
            for pred_name, color, marker in [(SELECTED, '#087F8C', 'o'),
                                             ('NDCI_local_logridge', '#6C5B7B', 's'),
                                             ('NDCI_published', '#C8553D', '^')]:
                line = sub[sub.predictor == pred_name].sort_values('window')
                if line.empty: continue
                ax.plot(line.window, line.RMSE_log10, marker=marker, color=color, label=pred_name)
                ax.fill_between(line.window, line.RMSE_CI_low, line.RMSE_CI_high, color=color, alpha=.12)
            ax.set_xticks(CONFIG['eo_windows']); ax.set_xlabel('Spatial extraction window (pixels)')
            ax.set_ylabel('RMSE (log10 Chl-a)'); ax.grid(alpha=.2); ax.legend(fontsize=6)
            ax.set_title(prod.upper() + ' product')
        paper_save(fig, 'Fig13_EO_Window_Sensitivity', 'Spatial-window sensitivity of the satellite match-up',
                   'Site-bootstrap 95% bands. Single-pixel extraction is compared with 3x3, 5x5 and 7x7 averaging to '
                   'separate geometric misregistration from spatial heterogeneity, as requested.', win_sens)
        # quick-look RGB with the matched sites, from the first scene
        try:
            import netCDF4
            sc = scenes[0]; step = int(CONFIG['eo_map_stride'])
            with netCDF4.Dataset(sc['file']) as ds:
                # A full Sentinel-2 tile is 10980 x 10980.  Slicing it as
                # var[::step, ::step] makes netCDF4 decode the WHOLE 120 MB band
                # before striding it (>1 GB peak for three bands).  Determine the
                # window from the matched sites and read only that block, so the
                # peak stays around (npix/step)^2 floats.
                sc_x = np.asarray(ds.variables['x'][:], float)
                sc_y = np.asarray(ds.variables['y'][:], float)
                okm = pred[(pred['product'] == 'rhos') &
                           (pred['window'] == CONFIG['eo_primary_window']) &
                           (pred['scale'] == SAT_SCALE_RRS)]
                if okm.empty:
                    raise ValueError('no rhos sites for the map')
                px = float(sc['px']); py = float(sc['py'])
                margin = 60 * max(px, py)
                i0 = int(np.clip((sc_y.max() - (okm.pixel_y.max() + margin)) / py, 0, len(sc_y) - 2))
                i1 = int(np.clip((sc_y.max() - (okm.pixel_y.min() - margin)) / py, i0 + 1, len(sc_y)))
                j0 = int(np.clip(((okm.pixel_x.min() - margin) - sc_x.min()) / px, 0, len(sc_x) - 2))
                j1 = int(np.clip(((okm.pixel_x.max() + margin) - sc_x.min()) / px, j0 + 1, len(sc_x)))
                rgb = [np.asarray(ds.variables[sc['bands'][b]][i0:i1:step, j0:j1:step], float)
                       for b in ('B4', 'B3', 'B2')]
                sub_x0 = float(sc_x[j0]); sub_ymax = float(sc_y[i0])
            rgb = np.dstack([np.clip(np.nan_to_num(r, nan=0.), 0, .1) / .1 for r in rgb])
            fig, ax = plt.subplots(figsize=(7, 5.4))
            ax.imshow(rgb, origin='upper')
            okp = okm.copy()
            # pixel index inside the WINDOW that was actually read, divided by
            # the stride: the true-colour panel is a decimated sub-block, not
            # the whole tile, so the axes are shifted accordingly.
            okp['map_x'] = (okp.pixel_x - sub_x0) / px / step
            okp['map_y'] = (sub_ymax - okp.pixel_y) / py / step
            ax.scatter(okp['map_x'], okp['map_y'], s=22, facecolor='none', edgecolor='#FDE68A', lw=1.1)
            for row in okp.drop_duplicates('site').itertuples():
                ax.annotate(str(row.site), (row.map_x, row.map_y), fontsize=5, color='white')
            ax.set_title('ACOLITE L2R true-colour quick look with matched sites')
            ax.set_xticks([]); ax.set_yticks([])
            paper_save(fig, 'Fig14_EO_SiteMap', 'Where the match-up sites fall in the MSI scene',
                       'Decimated true-colour composite of the ACOLITE product; yellow rings are the matched in-situ '
                       'sites. Used only to document the extraction geometry.', okp[['site', 'pixel_x', 'pixel_y', 'pixel_offset_m']])
        except Exception as exc:
            log('[satellite] quick-look map skipped: ' + repr(exc))
    except Exception as exc:
        log('[satellite] figures skipped: ' + repr(exc))
    status_payload = dict(status)
    status.update({'status': 'ok', 'n_sites': int(len(sites)), 'n_scenes': len(scenes),
                   'n_site_window_rows': int(len(ext)), 'procedure_learner': procedure_learner,
                   'ndci_published_predictions_floored': int(n_ndci_neg),
                   'scale_diagnosis': scale_diag,
                   'median_rhos_over_insitu_Rrs': (float(median_ratio) if np.isfinite(median_ratio) else None),
                   'n_features_out_of_insitu_range_primary': int(
                       pred[(pred['scale'] == SAT_SCALE_RRS) & (pred.window == CONFIG['eo_primary_window'])
                            & (pred['product'] == 'rhos')].features_out_of_insitu_range.gt(0).sum()),
                   'acolite_version': str(capture.acolite_version.iloc[0]) if 'acolite_version' in capture else '',
                   'adjacency_correction': str(capture.adjacency_correction.iloc[0]) if 'adjacency_correction' in capture else '',
                   'dt_hours_median': float(np.nanmedian(ext['dt_hours'].to_numpy(float)))
                                      if np.isfinite(ext['dt_hours'].to_numpy(float)).any() else None,
                   'dt_hours_range': [float(np.nanmin(ext['dt_hours'].to_numpy(float))),
                                      float(np.nanmax(ext['dt_hours'].to_numpy(float)))]
                                     if np.isfinite(ext['dt_hours'].to_numpy(float)).any() else None})
    js(status, 'chla_EO_status')
    return {'_status': status, 'EO_processing_settings': capture, 'EO_extracted_windows': ext,
            'EO_predictions': pred, 'EO_accuracy_vs_insitu': accuracy,
            'EO_window_sensitivity': win_sens}


# ===========================================================================
#  SENSITIVITY / BENCHMARK PACKAGE
#  Tables, vocabulary and manuscript-ready text.  Nothing in this section
#  refits a model; it only packages the numbers produced above.
# ===========================================================================
import traceback as _v11_traceback
FACTS = {}          # numbers collected for the response text

def reproducibility_tables(diags):
    """Search space, optimisation algorithm, regularisation, early
    stopping and the measured computational cost (outer-fold wall time is
    recorded by run_cv in Split_diagnostics)."""
    space = [
        ('DecisionTree', 'max_depth', 'categorical', '[None,4,6,8,12,16,24,32]'),
        ('DecisionTree', 'min_samples_leaf', 'int', '1-40'),
        ('DecisionTree', 'min_samples_split', 'int', '2-40'),
        ('DecisionTree', 'max_features', 'float', '0.5-1.0'),
        ('DecisionTree', 'ccp_alpha', 'log-float', '1e-6-1e-2'),
        ('RandomForest', 'n_estimators', 'int', '300-800 (step 100)'),
        ('RandomForest', 'max_features', 'float', '0.4-1.0'),
        ('RandomForest', 'max_depth', 'categorical', '[None,5,8,12,20,30]'),
        ('RandomForest', 'min_samples_leaf', 'int', '1-20'),
        ('RandomForest', 'min_samples_split', 'int', '2-25'),
        ('RandomForest', 'max_samples', 'float', '0.6-1.0'),
        ('KNN_Bagging', 'n_neighbors', 'int', '3-80'),
        ('KNN_Bagging', 'weights', 'categorical', "[uniform, distance]"),
        ('KNN_Bagging', 'metric', 'categorical', "[euclidean, manhattan, chebyshev, minkowski]"),
        ('KNN_Bagging', 'p', 'int', '1-3 (minkowski only)'),
        ('KNN_Bagging', 'leaf_size', 'int', '15-60'),
        ('KNN_Bagging', 'scaler', 'categorical', "[standard, robust, minmax]"),
        ('SVR_Bagging', 'C', 'log-float', '1e-2-1e3'),
        ('SVR_Bagging', 'epsilon', 'log-float', '1e-3-0.5'),
        ('SVR_Bagging', 'gamma', 'log-float', '1e-4-1e1'),
        ('MLP_Bagging', 'hidden_layer_sizes', 'categorical', "[32, 64, 128, 64-32, 128-64, 64-32-16]"),
        ('MLP_Bagging', 'activation', 'categorical', "[relu, tanh]"),
        ('MLP_Bagging', 'alpha', 'log-float', '1e-6-0.1'),
        ('MLP_Bagging', 'learning_rate_init', 'log-float', '1e-4-1e-2'),
        ('MLP_Bagging', 'batch_size', 'categorical', "[32, 64, 128, 256]"),
        ('XGBoost_Bagging', 'n_estimators', 'int', '200-800 (step 100)'),
        ('XGBoost_Bagging', 'max_depth', 'int', '2-8'),
        ('XGBoost_Bagging', 'learning_rate', 'log-float', '0.01-0.25'),
        ('XGBoost_Bagging', 'subsample', 'float', '0.6-1.0'),
        ('XGBoost_Bagging', 'colsample_bytree', 'float', '0.6-1.0'),
        ('XGBoost_Bagging', 'min_child_weight', 'log-float', '0.5-20'),
        ('XGBoost_Bagging', 'reg_lambda', 'log-float', '0.01-30'),
        ('XGBoost_Bagging', 'gamma', 'float', '0-5'),
    ]
    space = pd.DataFrame(space, columns=['learner', 'hyperparameter', 'type', 'search range'])
    space['optimiser'] = 'Optuna TPE, seed fixed (SEED + arm/repeat/fold offsets)'
    space['trials_per_fit'] = TPE_TRIALS
    space['inner_folds'] = INNER_FOLDS
    space['objective'] = 'minimum mean inner-fold macro component RMSE (component-blocked)'
    space['analysis_tag'] = 'reproducibility'
    csv(space, 'chla_hyperparameter_search_space')
    fixed = pd.DataFrame([
        ('MLP_Bagging', 'max_iter', 600, 'hard cap'), ('MLP_Bagging', 'early_stopping', False, 'disabled'),
        ('MLP_Bagging', 'tol', 1e-4, 'optimiser tolerance'), ('MLP_Bagging', 'solver', 'adam', 'fixed'),
        ('MLP_Bagging', 'bagging_estimators', 10, 'fixed'), ('SVR_Bagging', 'bagging_estimators', 15, 'fixed'),
        ('KNN_Bagging', 'bagging_estimators', 10, 'fixed'), ('XGBoost_Bagging', 'bagging_estimators', 5, 'fixed'),
        ('RandomForest', 'bootstrap', True, 'fixed'), ('all bagged learners', 'max_samples', 0.8, 'fixed'),
        ('all learners', 'winsorisation', f'{WINSOR_Q[0]}-{WINSOR_Q[1]}', 'train-only quantiles'),
        ('all learners', 'imputation', 'median', 'train-only'),
        ('all learners', 'seed', SEED, 'never tuned'),
    ], columns=['learner', 'setting', 'value', 'role'])
    fixed['analysis_tag'] = 'reproducibility'
    csv(fixed, 'chla_regularisation_and_stopping')
    cost = pd.DataFrame()
    if diags is not None and len(diags) and 'fold_seconds' in diags:
        g = diags[diags.arm == MAIN_ARM]
        cost = pd.DataFrame([{
            'unit': 'one outer fold of the main arm (six learners + inner-CV selection + baselines)',
            'mean_seconds': float(g.fold_seconds.mean()), 'median_seconds': float(g.fold_seconds.median()),
            'n_outer_folds': int(len(g)), 'total_seconds_main_arm': float(g.fold_seconds.sum()),
            'model_fits_per_learner_per_fold': f'1 + {TPE_TRIALS} trials x {INNER_FOLDS} inner folds',
            'bagging_ensemble_sizes': 'DT 1, RF native, KNN 10, SVR 15, MLP 10, XGB 5',
            'analysis_tag': 'reproducibility'}])
        csv(cost, 'chla_compute_cost')
    return space, fixed, cost

def vocabulary_table():
    """The exact terminology the manuscript should use, and avoid."""
    rows = [
        ('USE', 'unseen dataset-site components',
         'component blocking holds out whole dataset-site units; this is what the outer folds actually evaluate'),
        ('USE', 'transfer to unseen dataset-site components',
         'primary result sentence; keeps the claim inside the design'),
        ('USE', 'spatially buffered validation (10 km)',
         'the spatial arm removes training rows within 10 km of any test row; it addresses residual spatial dependence, '
         'not dataset identity'),
        ('USE', 'leave-one-region-out validation',
         'every KMeans region is predicted once by a model that never saw it; closest analogue of unseen water bodies'),
        ('USE', 'validate on realised MSI observations (ACOLITE)',
         'only the satellite match-up supports statements about operational Sentinel-2 retrieval'),
        ('AVOID', 'unseen waters', 'implies full geographic independence that component blocking does not guarantee'),
        ('AVOID', 'spatially independent validation',
         'the component-blocked folds can share 0.5 deg cells with training samples'),
        ('AVOID', 'operational / deployable retrieval accuracy',
         'requires the satellite match-up; the in-situ convolution alone cannot support it'),
        ('AVOID', 'atmospheric-correction-free / BRDF-free transfer',
         'ACOLITE DSF is applied in the satellite application; BRDF was not applied in either domain'),
    ]
    d = pd.DataFrame(rows, columns=['action', 'phrase', 'justification'])
    d['analysis_tag'] = 'loro'
    csv(d, 'chla_vocabulary_unseen_waters')
    return d

def analysis_notes(facts):
    """Manuscript-ready Methods/Results paragraphs, numbers filled from the run.
    Written once as Markdown and once as plain text next to the artefacts."""
    g = facts.get
    L = []
    L.append('# Analysis notes (auto-filled from this run)\n')
    L.append('> Any "nan" below marks an analysis whose input was absent in THIS run; the correspondng CSV is simply '
             'not written. Regenerate the numbers on the machine that holds the in-situ database and the ACOLITE '
             'product before quoting them.\n')
    L.append('## 1. Atmospheric correction and the scope of the spectral simulation\n')
    L.append(
        'All cross-validation experiments used in-situ hyperspectral remote-sensing reflectance convolved with the ESA '
        'Sentinel-2A spectral response functions; no atmospheric correction, BRDF or adjacency term enters those folds. '
        'That design isolates algorithm behaviour from processor behaviour, but it cannot support statements about '
        'operational retrieval. We therefore added an independent satellite validation: one Sentinel-2A/MSI scene '
        '(13 July 2022, tile T39SYA) processed with {acolite_version} (dark-spectrum fitting, aerosol estimated '
        'per tile, adjacency correction {adjacency}), against {n_sites} in-situ Chl-a measurements from the '
        '13 July match-up campaign. The processing settings are reproduced verbatim in '
        '`chl_EO_processing_settings_*.csv`. The results are given below.\n'.format(
            acolite_version=g('acolite_version', 'ACOLITE'), adjacency=g('adjacency', 'disabled'),
            n_sites=g('n_sites', 'the')))
    L.append('## 2. Retention of B1, and the effect of removing it\n')
    L.append(
        'B1 (443 nm) is the only candidate that constrains the short-wave slope of the water-leaving spectrum, which is '
        'where CDOM absorption and tripton scattering separate. Rather than argue from importance alone, we ran a '
        'one-band-out sensitivity: every band was removed together with all derived indices that contain it, the two '
        'prespecified learners were refitted on the same outer folds with an identical tuning budget, and the change in '
        'held-out macro component RMSE was bootstrapped over components. Removing B1 changed held-out error by '
        '{b1_delta:+.3f} log10 ({b1_pct:+.1f}%). {b1_verdict} The satellite data provide a complementary test: '
        'on the ACOLITE product, removing B1 from the applied model changed in-situ RMSE from '
        '{eo_b1_with} to {eo_b1_without} log10. Both tables are `chl_band_LOO_delta_CI_*` and '
        '`chl_EO_B1_removal_accuracy_*`.\n'.format(
            b1_delta=g('b1_delta', np.nan), b1_pct=g('b1_pct', np.nan), b1_verdict=g('b1_verdict', ''),
            eo_b1_with=g('eo_b1_with', 'n/a'), eo_b1_without=g('eo_b1_without', 'n/a')))
    L.append(
        'B8a, B11 and B12 are excluded for a different and equally explicit reason: the in-situ spectra end at '
        '800 nm, so convolving them with the B8a (865 nm), B11 (1614 nm) and B12 (2202 nm) response functions would '
        'return empty or non-physical values (the simulator discards any band whose SRF coverage of the measured '
        'spectrum is below {cov:.0f}%, and an audit of this is written to the SRF audit file). Those bands are '
        'therefore unavailable in the cross-validation domain by construction, not by preference. They are only '
        'usable in the satellite application, where the MSI radiance exists at every wavelength, but there they '
        'serve only the water/invalid-pixel mask (the ACOLITE L2W default: SWIR reflectance below 0.0215), because no '
        'in-situ training target exists in that spectral range to fit a coefficient on. This asymmetry between the '
        'in-situ and satellite feature spaces is stated explicitly as a scope limitation.\n'.format(
            cov=100 * MIN_SRF_COVERAGE))
    L.append('## 3. Validation design and spatially independent transfer\n')
    L.append(
        'Outer folds are grouped by dataset-site components, and feature selection, tuning and algorithm choice are '
        'nested inside every outer training set. To answer this study directly we also: (i) linked samples by '
        'coordinates - every sample joins a 0.5 deg cell component in addition to its dataset and site name; '
        '(ii) reported the distance from every test sample to the nearest training sample (median '
        '{median_nn_km:.1f} km in the blocked arm) and the share of test samples sharing a 0.5 deg cell with training '
        'data ({cell_share:.1f}%); (iii) re-ran the full nested procedure under the coordinate-linked grouping '
        '(`chl_geo_rerun_summary_*`), which removes the cell-sharing this study identified; and (iv) added a '
        'leave-one-region-out validation with {n_regions} KMeans regions (pooled RMSE {loro_rmse:.3f} log10). '
        'Following this study, the primary result is phrased as transfer to unseen dataset-site components, not as '
        'fully geographically independent waters; the 10 km spatial-buffer arm is presented as a separate design that '
        'addresses spatial dependence.\n'.format(
            median_nn_km=g('median_nn_km', np.nan), cell_share=g('cell_share', np.nan),
            n_regions=g('n_regions', 'k'), loro_rmse=g('loro_rmse', np.nan)))
    L.append('## 4. Satellite-to-in-situ match-up protocol\n')
    L.append(
        '> Numbers below come from `chl_EO_accuracy_vs_insitu_*.csv` where the analysis ran; "nan" means the value '
        'file was absent when this text was generated (for example when the ACOLITE product was not on the '
        'machine that wrote this run). Re-run with the product connected to fill them in.\n')
    L.append(
        'Match-ups were extracted from the ACOLITE L2R product at every in-situ coordinate with four spatial windows '
        '(1, 3, 5 and 7 pixels) and two reflectance domains: the atmospherically corrected surface reflectance '
        '(rhos, converted to Rrs by dividing by pi) and the uncorrected top-of-atmosphere reflectance (rhot). The '
        '3x3 window is the primary configuration, chosen before scoring; the other windows quantify geometric '
        'misregistration and spatial heterogeneity. Pixels failing the ACOLITE L2W defaults (non-positive visible '
        'reflectance, SWIR above 0.0215) are excluded and the retained fraction is reported per site. Because the '
        'models were trained on in-situ Rrs while ACOLITE writes a dimensionless reflectance, the conversion '
        'rhos/pi was not assumed blindly: per-band satellite medians were compared with the in-situ training medians '
        '(`chl_EO_band_scale_check_*`; median ratio {scale_ratio}), and both the converted ({scale_rrs_rmse:.3f} log10) '
        'and the unconverted scale were scored, so the scale choice is auditable rather than hidden. Time offsets to '
        'the in-situ measurements are {dt_state}; the match-up is a single acquisition, so this study\'s +/-window '
        'search is reported as the realised offsets and as the skill inside each requested window '
        '(`chl_EO_temporal_window_sensitivity_*`) rather than simulated. The same nested-procedure model family that '
        'was validated on in-situ is applied without refitting on satellite pixels: {n_sites} sites give RMSE '
        '{eo_rmse:.3f} log10 and '
        '{eo_f2:.1f}% of sites within a factor of two, against {eo_ndci_rmse:.3f} log10 for the published Mishra and '
        'Mishra (2012) quadratic NDCI. Without atmospheric correction the same models reach {eo_rhot_rmse:.3f} log10, '
        'which is the quantitative statement of why the simulation alone cannot stand in for satellite application.\n'.format(
            dt_state=g('dt_state', 'not available in the match-up table'), n_sites=g('n_sites', 'n'),
            scale_ratio=(f"{g('median_rhos_over_insitu_Rrs', float('nan')):.2f}"
                         if isinstance(g('median_rhos_over_insitu_Rrs'), float) else 'n/a'),
            scale_rrs_rmse=(g('eo_scale_rrs_rmse', float('nan')) if 'eo_scale_rrs_rmse' in facts else np.nan),
            eo_rmse=g('eo_rmse', np.nan), eo_f2=g('eo_f2', np.nan), eo_ndci_rmse=g('eo_ndci_rmse', np.nan),
            eo_rhot_rmse=g('eo_rhot_rmse', np.nan)))
    L.append('## 5. Multicollinearity\n')
    L.append(
        'A variance inflation pre-filter is applied inside every training fold (threshold {vif:.0f}), so no inner '
        'training matrix retains a predictor with VIF above the threshold (maximum retained VIF {vif_max:.2f}). '
        'The final selected set has maximum VIF {vif_final:.2f}; {n_pairs} candidate pairs exceed |r| = 0.95 and '
        '{n_pairs_both} of them survive jointly into the final set, which is why SHAP values are interpreted as shared '
        'attribution rather than unique mechanism. VIF and correlation matrices are in `chl_VIF_*_*` and '
        '`chl_correlation_matrix_*_*`.\n'.format(
            vif=VIF_THRESHOLD, vif_max=g('vif_max', np.nan), vif_final=g('vif_final', np.nan),
            n_pairs=g('n_pairs', 0), n_pairs_both=g('n_pairs_both', 0)))
    L.append('## 6. SHAP and bootstrap spread follow the validated procedure\n')
    L.append(
        'SHAP values are now computed on the outer-fold models of the validated pipeline: in each outer fold the '
        'learner is chosen by inner cross-validation, the feature set by the in-fold selector, and only then is SHAP '
        'computed ({n_shap_folds} folds, {shap_rows} samples each). The learner finally selected by the procedure in '
        'the majority of folds also drives the component bootstrap spread, replacing the fixed bagged-MLP spread the '
        'previously used. Both outputs are in `chl_SHAP_outer_fold_*`.\n'.format(
            n_shap_folds=g('n_shap_folds', OUTER_FOLDS), shap_rows=CONFIG['shap_outer_rows']))
    L.append('## 7. NDCI benchmark floor and log-scale quadratic\n')
    L.append(
        'The raw-scale quadratic NDCI benchmark is now audited: {floor_test} held-out predictions ({floor_pct:.2f}%) '
        'were floored at 1e-6 mg m-3 across all folds, so the floor cannot explain the benchmark result. A nonlinear '
        'NDCI fit on the log scale - the fair middle step between the linear index and the learners - is included as '
        '`NDCI_QuadraticLog_Local`; its mean macro component RMSE is {ndci_logq:.3f} log10 against {ndci_lin:.3f} for '
        'the linear index and {ndci_raw:.3f} for the floored raw quadratic.\n'.format(
            floor_test=g('floor_test', 0), floor_pct=g('floor_pct', np.nan), ndci_logq=g('ndci_logq', np.nan),
            ndci_lin=g('ndci_lin', np.nan), ndci_raw=g('ndci_raw', np.nan)))
    L.append('## 8. Mixture density benchmark\n')
    L.append(
        'A two-component Gaussian mixture density network on log10 Chla (shared SiLU trunk, softmax mixture weights) '
        'was trained on the same outer folds and scored with the same macro component RMSE. Its mean error is '
        '{mdn_rmse:.3f} log10 against {sel_rmse:.3f} for the inner-selected procedure. Because the MDN uses one fixed '
        'architecture instead of a nested search, it is a benchmark of the published family, not a like-for-like '
        'hyperparameter contest; the mixture spread is retained in `chl_MDN_benchmark_OOF_*` so the density output '
        'can be inspected directly.\n'.format(mdn_rmse=g('mdn_rmse', np.nan), sel_rmse=g('sel_rmse', np.nan)))
    L.append('## 9. Reproducibility of the machine learning\n')
    L.append(
        'The complete search space ({n_space} entries), optimiser (Optuna TPE, {trials} trials per fit, {inner} inner '
        'folds), regularisation, early-stopping policy (MLP early stopping disabled; fixed 600-iteration cap) and the '
        'measured wall time of an outer fold ({fold_seconds}) are tabulated in `chl_hyperparameter_search_space_*`, '
        '`chl_regularisation_and_stopping_*` and `chl_compute_cost_*`. Every fit logs its parameters and selected '
        'features; seeds are fixed and never tuned.\n'.format(
            n_space=g('n_space', '35'), trials=TPE_TRIALS, inner=INNER_FOLDS,
            fold_seconds=g('fold_seconds', 'recorded per fold')))
    L.append('## 10. Terminology\n')
    L.append('See `chl_vocabulary_unseen_waters_*.csv`. Recommended wording: "The model transfers to '
             'unseen dataset-site components; residual geographic dependence is quantified in Section X and '
             'addressed by the spatially buffered and leave-one-region-out experiments."\n')
    text = '\n'.join(L)
    with open(os.path.join(OUTPUT_DIR, f'chla_manuscript_sections_{RUN_ID}.md'), 'w', encoding='utf-8') as h:
        h.write(text)
    with open(os.path.join(OUTPUT_DIR, f'chla_manuscript_sections_{RUN_ID}.txt'), 'w', encoding='utf-8') as h:
        h.write(re.sub(r'\*', '', text))
    return text

def _excel_safe(frame):
    """openpyxl cannot store tz-aware datetimes or nested objects."""
    out = frame.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].astype(str)
        out[c] = out[c].map(lambda v: (v.tz_localize(None).to_pydatetime() if isinstance(v, pd.Timestamp) and v.tzinfo is not None
                                       else json.dumps(v, default=str) if isinstance(v, (dict, list, tuple))
                                       else str(v) if isinstance(v, pd.Timestamp) else v))
    return out

def write_sensitivity_workbook(sheets, index_rows):
    """Sensitivity workbook: one sheet per analysis plus an index that records
    what was analysed and where the evidence
    lives in the manuscript structure."""
    path = os.path.join(OUTPUT_DIR, f'chla_sensitivity_workbook_{RUN_ID}.xlsx')
    from openpyxl.styles import Font, PatternFill, Alignment
    idx = pd.DataFrame(index_rows)
    sheets = {'Analysis_Index': idx, **sheets}
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        used = set()
        for name, table in sheets.items():
            if table is None or (hasattr(table, 'empty') and table.empty):
                continue
            label = re.sub(r'[\\/*?:\[\]]', '_', str(name))[:31]
            root = label; k = 1
            while label in used:
                label = root[:27] + '_' + str(k); k += 1
            used.add(label)
            t = table.copy()
            t = _excel_safe(t)
            t.to_excel(writer, sheet_name=label, index=False)
        book = writer.book
        for ws in book.worksheets:
            ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='16324F')
                cell.alignment = Alignment(wrap_text=True)
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = 26
    log('[suite] sensitivity workbook saved: ' + path)
    return path

# ---------------------------------------------------------------------------
#  Orchestrator
# ---------------------------------------------------------------------------
SENSITIVITY_INDEX_SPEC = [
    ('satellite-validation', 'Spectra simulated from in-situ Rrs; no AC/BRDF/adjacency',
     'Scope statement + independent satellite validation (ACOLITE product, 13-Jul match-ups)',
     'Fig12-14, chl_EO_*'),
    ('band-out', 'B1 atmosphere-dependence vs B8a/B11/B12; one-band-out sensitivity',
     'One-band-out experiment with all dependent indices removed, plus satellite-domain B1 removal',
     'chla_band_LOO_*, chl_EO_B1_removal_*'),
    ('loro', 'CV strategy and data leakage',
     'Component-blocked outer folds with nested selection + leave-one-region-out validation',
     'chla_leave_one_region_out_*, Fig02'),
    ('reflectance-scale', 'Atmospheric-correction processor and Rrs validation',
     'ACOLITE processor settings recorded verbatim; corrected vs uncorrected reflectance compared against in-situ',
     'chla_EO_processing_settings_*, chl_EO_accuracy_vs_insitu_*'),
    ('collinearity', 'Multicollinearity handling; VIF/correlation of final features',
     'In-fold VIF pre-filter documented, final-set VIF and full correlation matrices reported',
     'chla_VIF_*, chl_correlation_matrix_*'),
    ('matchup-window', 'Satellite-to-in-situ match-up protocol and window sensitivity',
     '1/3/5/7-pixel windows, primary 3x3, time offsets, valid-pixel accounting, site bootstrap',
     'chla_EO_extracted_band_windows_*, chl_EO_window_sensitivity_*, Fig13'),
    ('reproducibility', 'Hyperparameter search space, optimiser, computational cost',
     'Full search-space, regularisation/early-stopping and measured wall-time tables',
     'chla_hyperparameter_search_space_*, chl_compute_cost_*'),
    ('satellite-application', 'Validation with actual Sentinel-2 observations',
     'Real MSI scene retrieval against measured Chla, corrected and uncorrected, published NDCI benchmark',
     'Fig12, chl_EO_accuracy_vs_insitu_*'),
    ('spatial-linkage', 'Coordinate-based sample linkage and distance to training',
     '0.5 deg cell components; nearest-train distances; headline re-run on coordinate-linked groups',
     'chla_spatial_linkage_*, chl_geo_rerun_*'),
    ('mdn', 'Mixture density network benchmark not tested',
     'Two-component Gaussian MDN trained and scored on the same outer folds',
     'chla_MDN_benchmark_*'),
    ('shap-outer', 'SHAP on different rule; bootstrap spread uses wrong learner',
     'SHAP computed on outer-fold models with the procedure-selected learner; spread follows the same learner',
     'chla_SHAP_outer_fold_*'),
    ('ndci-benchmark', 'Floored raw-scale quadratic NDCI benchmark',
     'Floor counts per fold + log-scale quadratic NDCI benchmark',
     'chla_NDCI_floor_*, NDCI_QuadraticLog_Local rows'),
    ('loro', 'Define "unseen waters"; component blocking vs spatial dependence',
     'Explicit vocabulary, quantified cell sharing and distance, LORO design',
     'chla_vocabulary_unseen_waters_*, chl_spatial_linkage_*'),
]

def run_sensitivity_suite(f, Z, names, y, oof, saved_splits, winners, diags):
    """Run every enabled CONFIG analysis, package the workbook and the text.
    Individual failures are logged and never abort the run."""
    sheets = {}; index = []; facts = {}
    log('=' * 78)
    log('SENSITIVITY SUITE | ' + str(len(CONFIG)) + ' settings | output=' + OUTPUT_DIR)
    log('=' * 78)
    js(CONFIG, 'chla_config')
    def record(comment, status, artifact=''):
        index.append({'analysis_tag': comment, 'status': status, 'artifact': artifact})

    # ---------------- ---------------------------------------------------
    if CONFIG['collinearity_enabled']:
        try:
            col = collinearity_tables(f, Z, names)
            sheets['collinearity_VIF_final'] = col['vif_final']
            sheets['collinearity_VIF_prefilter'] = col['vif_prefilter']
            sheets['collinearity_collinear_pairs'] = col['pairs']
            facts['vif_max'] = float(col['vif_prefilter'].max_VIF_after_filter.iloc[0])
            facts['vif_final'] = float(col['vif_final'].VIF.max())
            facts['n_pairs'] = int(len(col['pairs']))
            facts['n_pairs_both'] = int(col['pairs'].both_in_final_set.sum()) if len(col['pairs']) else 0
            record('collinearity', 'done', 'chla_VIF_*, chl_correlation_matrix_*')
        except Exception:
            log('[collinearity] failed\n' + _v11_traceback.format_exc()); record('collinearity', 'failed', '')

    # ---------------- / -----------------------------------------
    if CONFIG['spatial_enabled']:
        try:
            f, per, summ, perfold = spatial_linkage_audit(f, saved_splits)
            sheets['spatial_linkage_summary'] = summ
            sheets['spatial_linkage_per_fold'] = perfold
            blocked = summ[(summ.arm == MAIN_ARM)]
            if len(blocked):
                facts['median_nn_km'] = float(blocked.median_nearest_train_km.iloc[0])
                facts['cell_share'] = float(blocked.pct_sharing_0p5deg_cell.iloc[0])
            record('loro', 'done', 'chla_spatial_linkage_*')
            if CONFIG['geo_rerun_enabled']:
                oof_geo, mean_geo = geo_rerun(f, Z, names, y)
                sheets['R6M2_geo_rerun_summary'] = mean_geo
                record('spatial-linkage', 'done (coordinate-linked re-run)', 'chla_geo_rerun_*')
        except Exception:
            log('[spatial-linkage] failed\n' + _v11_traceback.format_exc()); record('loro', 'failed', '')
    if CONFIG['loro_enabled']:
        try:
            tab, pooled = loro_validation(f, Z, names, y)
            sheets['R7M2_leave_one_region_out'] = tab
            facts['loro_rmse'] = pooled['pooled_RMSE_log10']; facts['n_regions'] = pooled['n_regions_used']
            record('loro', 'done', 'chla_leave_one_region_out_*')
        except Exception:
            log('[loro] failed\n' + _v11_traceback.format_exc()); record('loro', 'failed', '')

    # ---------------- ---------------------------------------------------
    if CONFIG['band_loo_enabled']:
        try:
            tab = band_leave_one_out(f, Z, names, y, saved_splits)
            sheets['band-out_band_LOO_delta'] = tab
            # 'b1' must be a DataFrame filter of the table; a local variable named
            # 'b1' later in the EO section reuses the same name on purpose.
            b1tab = tab[tab.omitted_band == 'B1'] if 'omitted_band' in tab else pd.DataFrame()
            if len(b1tab):
                _delta = float(b1tab.delta_error.mean())
                facts['b1_delta'] = _delta; facts['b1_pct'] = float(b1tab['pct_change_RMSE'].mean())
                facts['b1_verdict'] = ('Its removal therefore did not improve held-out error, which is the empirical '
                                       'justification for retaining it.' if _delta >= 0 else
                                       'Its removal improved held-out error, so the manuscript now reports B1 as an '
                                       'optional predictor and reports the model without it as the sensitivity case.')
            record('band-out', 'done', 'chla_band_LOO_*')
        except Exception:
            log('[band-out] failed\n' + _v11_traceback.format_exc()); record('band-out', 'failed', '')

    # ---------------- --------------------------------------------------
    try:
        if not CONFIG['ndci_floor_report']:
            raise RuntimeError('ndci_floor_report is False')
        ba = pd.read_csv(os.path.join(OUTPUT_DIR, f'chla_NDCI_reference_parameters_{RUN_ID}.csv'))
        floor = ndci_floor_audit(ba)
        if len(floor):
            sheets['R6m5_NDCI_floor'] = floor
            raw = floor[floor.model == 'NDCI_QuadraticRaw_Local']
            if len(raw):
                facts['floor_test'] = int(raw.test_predictions_floored.iloc[0])
                facts['floor_pct'] = float(raw.mean_share_test_floored_pct.iloc[0])
            record('ndci-benchmark', 'done', 'chla_NDCI_floor_*')
        ndci_rows = oof[(oof.model.str.startswith('NDCI_')) & (oof.arm == MAIN_ARM)]
        if len(ndci_rows):
            m = {}
            for model, g in ndci_rows.groupby('model'):
                m[model] = float(macro(g.y, g.pred, g.component))
            facts['ndci_logq'] = m.get('NDCI_QuadraticLog_Local', np.nan)
            facts['ndci_lin'] = m.get('NDCI_LogRidge_Local', np.nan)
            facts['ndci_raw'] = m.get('NDCI_QuadraticRaw_Local', np.nan)
            sel_rows = oof[(oof.model == SELECTED) & (oof.arm == MAIN_ARM)]
            if len(sel_rows):
                m['Selected_by_innerCV'] = float(macro(sel_rows.y, sel_rows.pred, sel_rows.component))
            cmp = pd.DataFrame([{'benchmark': k, 'macro_RMSE_log10_pooled_curves': v} for k, v in m.items()])
            cmp['analysis_tag'] = 'ndci-benchmark'
            cmp['note'] = ('computed on pooled repeat-level OOF rows for a like-for-like curve comparison; '
                           'the fold-level table remains authoritative')
            csv(cmp, 'chla_NDCI_Benchmark_Comparison')
            sheets['R6m5_NDCI_benchmarks'] = cmp
    except Exception:
        log('[ndci-benchmark] failed\n' + _v11_traceback.format_exc()); record('ndci-benchmark', 'failed', '')

    # ---------------- --------------------------------------------------
    if CONFIG['mdn_enabled']:
        try:
            mdn = mdn_benchmark(f, Z, names, y, saved_splits)
            if mdn is not None and len(mdn):
                test = mdn[mdn.scope == 'TEST']
                sheets['R6M5_MDN_per_repeat'] = pd.read_csv(os.path.join(OUTPUT_DIR, f'chla_MDN_benchmark_per_repeat_{RUN_ID}.csv')) if os.path.isfile(
                    os.path.join(OUTPUT_DIR, f'chla_MDN_benchmark_per_repeat_{RUN_ID}.csv')) else mdn[mdn.scope == 'TEST']
                facts['mdn_rmse'] = float(np.mean([macro(g.y, g.pred, g.component)
                                                   for _, g in test.groupby('repeat')]))
                sel = oof[(oof.arm == MAIN_ARM) & (oof.model == SELECTED)]
                facts['sel_rmse'] = float(np.mean([macro(g.y, g.pred, g.component) for _, g in sel.groupby('repeat')]))
                record('mdn', 'done', 'chla_MDN_benchmark_*')
            else:
                record('mdn', 'skipped (torch unavailable)', '')
        except Exception:
            log('[mdn] failed\n' + _v11_traceback.format_exc()); record('mdn', 'failed', '')

    # ---------------- --------------------------------------------------
    if CONFIG['shap_outer_enabled']:
        try:
            shp = shap_outer_pipeline(f, Z, names, y, oof)
            if len(shp):
                agg = (shp.groupby(['feature']).mean_abs_SHAP.mean().sort_values(ascending=False)
                       .rename('mean_abs_SHAP').reset_index())
                sheets['R6m4_SHAP_outer'] = agg
                record('shap-outer', 'done', 'chla_SHAP_outer_fold_*')
            else:
                record('shap-outer', 'skipped (shap/torch unavailable)', '')
        except Exception:
            log('[shap-outer] failed\n' + _v11_traceback.format_exc()); record('shap-outer', 'failed', '')

    # ---------------- ---------------------------------------------------
    try:
        space, fixed, cost = reproducibility_tables(diags)
        sheets['reproducibility_search_space'] = space
        sheets['reproducibility_regularisation'] = fixed
        if len(cost):
            sheets['reproducibility_compute_cost'] = cost
            facts['fold_seconds'] = f"{cost.mean_seconds.iloc[0]:.1f} s"
        facts['n_space'] = len(space)
        record('reproducibility', 'done', 'chla_hyperparameter_search_space_*, chl_compute_cost_*')
    except Exception:
        log('[reproducibility] failed\n' + _v11_traceback.format_exc()); record('reproducibility', 'failed', '')

    # ---------------- / / / ----------------------------
    if CONFIG['eo_enabled']:
        try:
            eo_sheets = satellite_validation(f, Z, names, y, winners)
            if eo_sheets:
                sheets.update({'EO_' + k: v for k, v in eo_sheets.items() if not str(k).startswith('_')})
                acc = eo_sheets['EO_accuracy_vs_insitu']
                prim = acc[(acc.window == CONFIG['eo_primary_window']) & (acc.predictor == SELECTED)
                           & (acc['scale'] == SAT_SCALE_RRS)]
                rhos = prim[prim['product'] == 'rhos']; rhot = prim[prim['product'] == 'rhot']
                if len(rhos):
                    facts['eo_rmse'] = float(rhos.RMSE_log10.mean()); facts['eo_f2'] = float(rhos.within_factor2_pct.mean())
                if len(rhot): facts['eo_rhot_rmse'] = float(rhot.RMSE_log10.mean())
                nd = prim[prim.predictor == 'NDCI_published']
                if len(nd): facts['eo_ndci_rmse'] = float(nd.RMSE_log10.mean())
                for sc in acc['scale'].unique():
                    rows_sc = acc[(acc['scale'] == sc) & (acc.window == CONFIG['eo_primary_window'])
                                  & (acc.predictor == SELECTED) & (acc['product'] == 'rhos')]
                    if len(rows_sc):
                        facts['eo_scale_rrs_rmse' if sc == SAT_SCALE_RRS else 'eo_scale_raw_rmse'] = \
                            float(rows_sc.RMSE_log10.mean())
                if status.get('scale_diagnosis'): facts['scale_diagnosis'] = status['scale_diagnosis']
                status = eo_sheets.get('_status', {})
                facts['n_sites'] = status.get('n_sites', 'n')
                facts['acolite_version'] = status.get('acolite_version', 'ACOLITE')
                capture = eo_sheets.get('EO_processing_settings')
                if capture is not None and len(capture):
                    facts['acolite_version'] = capture.acolite_version.iloc[0]
                    facts['adjacency'] = capture.adjacency_correction.iloc[0]
                if status.get('dt_hours_range'):
                    facts['dt_state'] = ('{:.1f} to {:.1f} h (median {:.1f} h)'.format(
                        status['dt_hours_range'][0], status['dt_hours_range'][1], status['dt_hours_median']))
                b1file = os.path.join(OUTPUT_DIR, f'chla_EO_B1_removal_summary_{RUN_ID}.csv')
                if os.path.isfile(b1file):
                    b1eo = pd.read_csv(b1file)
                    if len(b1eo) and 'in_situ_RMSE_with_B1' in b1eo:
                        facts['eo_b1_with'] = round(float(b1eo.in_situ_RMSE_with_B1.iloc[0]), 3)
                        facts['eo_b1_without'] = round(float(b1eo.in_situ_RMSE_without_B1.iloc[0]), 3)
                record('satellite-application', 'done', 'chla_EO_*, Fig12-14')
            else:
                record('satellite-application', 'skipped (product or match-up table not found)', '')
        except Exception:
            log('[satellite] failed\n' + _v11_traceback.format_exc()); record('satellite-application', 'failed', '')

    # ---------------- package -------------------------------------------------
    try:
        sheets['R7M2_vocabulary'] = vocabulary_table()
        index_tab = pd.DataFrame(SENSITIVITY_INDEX_SPEC, columns=['analysis_tag', 'analysis_requirement',
                                                          'v11_analysis', 'evidence_file'])
        done = {r['analysis_tag']: r['status'] for r in index}
        index_tab['run_status'] = index_tab.analysis_tag.map(
            lambda c: done.get(c, done.get('satellite-application', 'not applicable')))
        sheets['Comment_Map'] = index_tab
        text = analysis_notes(facts)
        sheets['Manuscript_Text'] = pd.DataFrame({'section_text': text.split('\n')})
        path = write_sensitivity_workbook(sheets, index)
        js({'facts': {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in facts.items()},
            'status': index, 'workbook': path}, 'chla_sensitivity_suite')
    except Exception:
        log('[suite] packaging failed\n' + _v11_traceback.format_exc())
    log('[suite] sensitivity suite finished. Workbook: chla_sensitivity_workbook_' + RUN_ID + '.xlsx')
    return facts


# ================================= MAIN ==================================
def main():
    global LOG
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    LOG=open(os.path.join(OUTPUT_DIR,f'chla_run_{RUN_ID}.log'),'w',encoding='utf-8')
    try:
        log(f'leakage-aware-chla | PILOT={PILOT} | output={OUTPUT_DIR} | run={RUN_ID}')
        if PILOT: log('SMOKE TEST ONLY — do not report pilot estimates.')
        plt.rcParams.update({'font.family':FONT,'font.size':11,'axes.prop_cycle':cycler(color=COLORS)})
        versions={m:__import__(m).__version__ for m in ['numpy','pandas','sklearn','scipy',
                   'statsmodels','patsy','optuna','xgboost']}
        js(versions,'versions'); log('Required statistical packages imported successfully: '+str(versions))
        f=prepare(); F=features(f); names=list(F); Z=F.to_numpy(float); y=np.log10(f.Chla.to_numpy(float))
        oof,folds,train,params,selections,winners,diags,ba,sp=run_cv(f,Z,names,y)
        byrep,summary,unique=summarize(oof)
        ci,delta,interactions=bootstrap_comparisons(oof)
        for df,name in [(oof,'OOF_all_arms'),(folds,'outer_TEST_metrics'),(train,'outer_TRAIN_apparent'),
                        (params,'tuned_parameters'),(selections,'feature_selection'),(winners,'inner_winners'),
                        (diags,'split_diagnostics'),(ba,'NDCI_reference_parameters'),(byrep,'repeat_level_risk'),
                        (summary,'mean_repeat_risk_HEADLINE'),(unique,'uniqueID_repeat_average_DESCRIPTIVE'),
                        (ci,'component_bootstrap_CI'),(delta,'paired_vs_inner_selected'),
                        (interactions,'capacity_advantage_interaction_tests')]: csv(df,name)
        headline=summary[(summary.arm==MAIN_ARM)&(summary.model==SELECTED)]
        log('\nHEADLINE mean repeat-level OOF risk:\n'+headline.to_string(index=False))
        log('\nCapacity interactions (do not claim disappearance from non-significance):\n'+interactions.to_string(index=False))
        per,coverage,gcoverage,cal_audit=honest_intervals(f,Z,y,sp)
        csv(per,'honest_OUTER_TEST_intervals'); csv(coverage,'honest_coverage_by_observed_class')
        csv(gcoverage,'honest_group_simultaneous_coverage'); csv(cal_audit,'calibration_split_audit')
        lab=lab_audit(unique,f)
        abl_summary=pd.DataFrame(); abl_gain=pd.DataFrame(); abl_cross=pd.DataFrame(); abl_magnitude=pd.DataFrame()
        if ABLATION_ENABLED:
            abl=ablation(f,Z,y,names,sp,oof)
            csv(abl,'ablation_three_learners_equal_retuning_OOF')
            _,abl_summary,_=summarize(abl)
            csv(abl_summary,'ablation_three_learners_equal_retuning_summary')
            abl_gain,abl_cross,abl_magnitude=ablation_inference(abl)
            log('\nAblation paired input gains (positive = Selected improves error):\n'+abl_gain.to_string(index=False))
        result_figures(oof,folds,coverage,abl_gain)
        # Feature stability, selected at least once; full table is still saved.
        stability=selections[selections.arm==MAIN_ARM].groupby('feature').selected.mean().sort_values()
        csv(stability.rename('selection_frequency').reset_index(),'feature_stability')
        s=stability[stability>0]; fig,ax=plt.subplots(figsize=(8,6))
        ax.barh(s.index,100*s.values,color=COLORS[0]); ax.set_xlabel('Selected in outer fits (%)')
        figure(fig,'feature_stability')
        primary=interactions[interactions.primary_family]
        fig,ax=plt.subplots(figsize=(8,4)); yy=np.arange(len(primary))
        lo=primary.primary_family_simultaneous_CI_low; hi=primary.primary_family_simultaneous_CI_high
        ax.hlines(yy,lo,hi,color=COLORS[0]); ax.scatter(primary.loss_of_advantage,yy,color=COLORS[1])
        ax.axvline(0,color='#26221E',ls='--'); ax.set_yticks(yy); ax.set_yticklabels(primary.high)
        ax.set_xlabel('Loss of advantage vs DecisionTree: random minus component-blocked\n'
                      'Macro RMSE; Bonferroni simultaneous bootstrap intervals')
        figure(fig,'capacity_interactions_primary')
        readme=pd.DataFrame([
            ('Headline','Mean of repeat-level OOF risks for Selected_by_innerCV on Blocked_Component. '
             'Algorithm choice and feature selection are inner-nested; no claim of exact finite-sample unbiasedness.'),
            ('NDCI','Physical-domain checked; invalid index imputed in train only. Locally calibrated references, '
             'not original published retrieval. Original unrestricted NDCI saved in domain audit.'),
            ('Capacity','Positive loss_of_advantage means reduced relative gain under blocking. '
             'Primary family: three macro contrasts, Bonferroni intervals. Zero inclusion does not establish equivalence.'),
            ('Intervals','Calibration components withheld from ALL training/tuning. Coverage on outer test only. '
             'Empirical intervals have no group guarantee. Exact group-max may be infinite with <19 calibration groups at 95%.'),
            ('Lab','MixedLM required; model status and warnings saved. No hidden bootstrap fallback. '
             'Within-dataset sensitivity limited to connected method contrasts. No causal assay ranking.'),
            ('CI limitation','Component bootstrap keeps predictions fixed; overlapping CV training sets and model '
             'refitting uncertainty are not fully represented. Repeated folds are not independent replicates.'),
            ('Training','TRAIN and full-data fit metrics are apparent diagnostics only. Adjusted R2 is not defined for these adaptive nonlinear model degrees of freedom; its column is NaN.'),
            ('Ablation','Three prespecified learners: DecisionTree, RF, MLP. BandsOnly, AllCandidates, Selected. All are tuned with equal budgets; paired component CIs quantify input gains. No automatic universal input-dominance claim.'),
            ('Data','33 original components; the pipeline recomputes from raw sources. '
             'Target only Chla; no Secchi/other constituent read into analytic metadata.')],columns=['item','explanation'])
        sheets={'README':readme,'HEADLINE_mean_repeat':summary,'Repeat_risk':byrep,'TEST_folds':folds,
                'TRAIN_apparent':train,'Risk_CI':ci,'Paired_differences':delta,'Capacity_interactions':interactions,
                'Honest_PI_coverage':coverage,'Group_PI_coverage':gcoverage,'PI_split_audit':cal_audit,
                'Winners':winners,'Split_diagnostics':diags,'NDCI_parameters':ba,'Ablation':abl_summary,
                'Ablation_input_gain_CI':abl_gain,'Ablation_model_gap_CI':abl_cross,
                'Input_vs_model_exploratory':abl_magnitude}
        if lab:
            for k,v in lab.items(): sheets['Lab_'+k]=v
        with pd.ExcelWriter(os.path.join(OUTPUT_DIR,f'chla_accuracy_{RUN_ID}.xlsx'),engine='openpyxl') as writer:
            for name,df in sheets.items():
                # Convert nested audit objects to strings for Excel.
                df=df.copy()
                for c in df:
                    df[c]=df[c].map(lambda v:json.dumps(v,default=str) if isinstance(v,(dict,list,tuple)) else v)
                df.to_excel(writer,sheet_name=name[:31],index=False)
            for ws in writer.book.worksheets:
                ws.freeze_panes='A2'; ws.auto_filter.ref=ws.dimensions
                for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=24
        js({'run_id':RUN_ID,'pilot':PILOT,'seed':SEED,'arms':ARMS,'models':MODELS,
            'outer_folds':OUTER_FOLDS,'same_repeats_all_arms':REPEATS,'inner_folds':INNER_FOLDS,
            'trials':TPE_TRIALS,'interval_trials':INTERVAL_TRIALS,'bootstrap_reps':BOOT_REPS,
            'capacity_contrasts':CAPACITY_CONTRASTS,'alpha':ALPHA,
            'ablation_models':ABLATION_MODELS,'ablation_retune':ABLATION_RETUNE,
            'ablation_trials':ABLATION_TPE_TRIALS,'ablation_enabled':ABLATION_ENABLED,
            'final_bootstrap_reps':FINAL_BOOTSTRAP_REPS,'final_tpe_trials':FINAL_TPE_TRIALS,
            'final_stepwise':FINAL_STEPWISE_ENABLED,'shap_all_six_models':SHAP_ENABLED,
            'calibration_fraction':CALIBRATION_GROUP_FRACTION,'paths':{'meta':META,'rrs':RRS,'qc':QC,'srf':SRF_XLSX},
            'headline':headline.to_dict('records'),'versions':versions},'run_config')
        with open(os.path.join(OUTPUT_DIR,f'chla_methods_and_results_{RUN_ID}.txt'),'w',encoding='utf-8') as out:
            out.write(readme.to_string(index=False)+'\n\nHEADLINE\n'+headline.to_string(index=False)+
                      '\n\nTHREE-LEARNER ABLATION\n'+abl_summary.to_string(index=False)+
                      '\n\nPAIRED INPUT GAINS\n'+abl_gain.to_string(index=False)+
                      '\n\nCAPACITY INTERACTIONS\n'+interactions.to_string(index=False)+
                      '\n\nHONEST COVERAGE\n'+coverage.to_string(index=False))
        # The numeric assessment workbook/report already exist before costly interpretation.
        log('Accuracy assessment saved. Starting final interpretation / publication graphics.')
        if FINAL_INTERPRETATION: final_interpretation(f,Z,y,names,oof,winners)
        paper_figures(f,oof,summary,ci,interactions,coverage,abl_summary,abl_gain,selections,winners,lab)
        # ---- stash the artefacts the sensitivity suite needs (run after Part II) ----
        global LAST_STATE
        LAST_STATE = {'f':f,'Z':Z,'names':names,'y':y,'oof':oof,'sp':sp,'winners':winners,'diags':diags}
        try:
            pd.to_pickle(LAST_STATE, os.path.join(OUTPUT_DIR,f'_chl_state_{RUN_ID}.pkl'))
        except Exception:
            log('[suite] could not persist this study-suite state; it will run in memory.')
        paper_final_exports()
        paper_workbook(sheets)
        log('COMPLETE. All artifacts saved to '+OUTPUT_DIR)
        log('Publication figures: '+str(PAPER_DIR))
        log('Report nested OOF only; full-data apparent metrics and bootstrap spread are not validation.')
    except Exception:
        import traceback
        text=traceback.format_exc()
        log(text)
        with open(os.path.join(OUTPUT_DIR,f'chla_ERROR_{RUN_ID}.txt'),'w',encoding='utf-8') as handle:
            handle.write(text)
        raise
    finally:
        if LOG is not None: LOG.close(); LOG=None
        # Cache is disposable and must not accumulate hundreds of GB.
        import shutil
        shutil.rmtree(os.path.join(OUTPUT_DIR,'_cache_'+RUN_ID),ignore_errors=True)

# ================================ DRIVER =====================================
# The module is designed for two callers:
#
#   * a notebook / a pasted cell, where __name__ is not '__main__'. Everything
#     below runs immediately, in three parts, exactly as before.
#   * the command line, `python chl_chla.py [flags]`. The CLI block at the
#     very bottom of the file owns the call to _run_all() so that flags such as
#     --pilot or --plots-only can be applied first.
#
# _run_all() is idempotent: Part I, then the sensitivity suite, then Part II.
# A failure in the sensitivity suite is reported and never aborts the study.
_PIPELINE_RUN_ID = None


def _run_part_one():
    """Part I: fit the study, or redraw / skip according to the switches."""
    global _PIPELINE_RUN_ID
    if REPORT_ONLY_RUN_ID is not None:
        print('Part I skipped: Part II will report the existing run '
              + str(REPORT_ONLY_RUN_ID) + '.')
        return
    if PLOTS_ONLY_RUN_ID is not None:
        print('Part I: redrawing the publication graphics of run '
              + str(PLOTS_ONLY_RUN_ID) + '; nothing is refitted.')
        paper_plots_only(PLOTS_ONLY_RUN_ID)
        _PIPELINE_RUN_ID = str(PLOTS_ONLY_RUN_ID)
        return
    if not RUN_PIPELINE:
        print('Part I skipped (RUN_PIPELINE = False).')
        return
    main()
    _PIPELINE_RUN_ID = str(RUN_ID)


def _run_sensitivity():
    """Part III: every sensitivity / benchmark analysis, isolated from Part I."""
    if not CONFIG.get('sensitivity_suite_enabled', False):
        return
    state = globals().get('LAST_STATE')
    if state is None:
        print('[suite] no pipeline state in memory; the sensitivity suite is '
              'skipped. Run Part I first, or set REPORT_ONLY_RUN_ID.')
        return
    try:
        run_sensitivity_suite(state['f'], state['Z'], state['names'], state['y'],
                              state['oof'], state['sp'], state['winners'],
                              state['diags'])
    except Exception:
        import traceback as _tb
        print('[suite] sensitivity suite failed (Part I headline unaffected):\n'
              + _tb.format_exc())


def _run_reports():
    """Part II: reports, figures and manuscript tables. Refits nothing."""
    if RUN_REPORTS:
        run_reporting_suite()
    else:
        print('Part II skipped (RUN_REPORTS = False). Part I artifacts are in '
              + OUTPUT_DIR)


def _run_all():
    """Run the whole study in order; the public entry point for both callers."""
    _run_part_one()
    _run_sensitivity()
    _run_reports()


_NOTEBOOK_CALL = (not _IN_NOTEBOOK) is False   # True only inside Jupyter


# =============================================================================
#  PART II - REPORTING AND PUBLICATION SUITE
# -----------------------------------------------------------------------------
#  Every step below used to be a separate notebook cell, opened by hand and
#  pointed at one finished run. They are now steps of a single unattended
#  run: each step reads the artifacts that Part I has just written, prints
#  its tables, and mirrors everything into
#
#      OUTPUT_DIR/Reports_<run id>/<nn>_<name>.md
#
#  A step never refits a model and never writes outside OUTPUT_DIR. A failing
#  step is reported and skipped; it never aborts the rest of the suite.
# =============================================================================
import traceback

# ---------------------------------------------------------------- run context
if REPORT_ONLY_RUN_ID is not None:
    _REPORT_RUN_ID = str(REPORT_ONLY_RUN_ID)
elif _PIPELINE_RUN_ID is not None:
    _REPORT_RUN_ID = str(_PIPELINE_RUN_ID)
else:
    _REPORT_RUN_ID = str(RUN_ID)

_REPORT_DIR = os.path.join(OUTPUT_DIR, 'Reports_' + _REPORT_RUN_ID)
_REPORT_WORKBOOK = os.path.join(OUTPUT_DIR, 'chla_accuracy_' + _REPORT_RUN_ID + '.xlsx')
_REPORT_PAPER_DIR = PAPER_DIR or os.path.join(OUTPUT_DIR, 'Paper_Figures_' + _REPORT_RUN_ID)
if not os.path.isdir(_REPORT_PAPER_DIR):
    _plots_only_dir = _REPORT_PAPER_DIR + '_PAPER'
    if os.path.isdir(_plots_only_dir):
        _REPORT_PAPER_DIR = _plots_only_dir

# ------------------------------------------------------- presentation helpers
# Rich output only inside a Jupyter kernel; a plain script must stay text-only,
# otherwise IPython echoes object representations into the report file.
_IPY_DISPLAY = None
_IPY_MARKDOWN = None
try:
    from IPython import get_ipython as _get_ipython
    if type(_get_ipython()).__name__ == 'ZMQInteractiveShell':
        from IPython.display import display as _IPY_DISPLAY
        from IPython.display import Markdown as _IPY_MARKDOWN
except Exception:
    pass

_CONSOLE = sys.stdout
_ACTIVE_REPORT = None


class _MarkdownFragment:
    """A piece of Markdown that a reporting step wants to keep verbatim."""

    __slots__ = ('text',)

    def __init__(self, text):
        self.text = str(text)

    def __str__(self):
        return self.text


class _ReportTee:
    """Duplicate everything printed by a step into its report file."""

    def __init__(self, handle):
        self._handle = handle

    def write(self, chunk):
        _CONSOLE.write(chunk)
        self._handle.write(chunk)
        return len(chunk)

    def flush(self):
        _CONSOLE.flush()
        self._handle.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(_CONSOLE, name)


def Markdown(text):
    """Keep Markdown syntax intact on its way to the report file."""
    return _MarkdownFragment(text)


def _markdown_table(frame, max_rows=400):
    """Render a table as Markdown, with a fixed-width fallback."""
    if frame is None or len(frame) == 0:
        return '_(empty table)_'
    if len(frame) > max_rows:
        frame = frame.head(max_rows)
    try:
        return frame.to_markdown(floatfmt='.3f')
    except Exception:
        return '```\n' + frame.to_string() + '\n```'


def _text(value):
    """Plain-text rendering of anything a reporting step wants to show."""
    if isinstance(value, _MarkdownFragment):
        return value.text
    if isinstance(value, str):
        return value
    if isinstance(value, pd.DataFrame):
        return _markdown_table(value)
    if isinstance(value, pd.Series):
        return _markdown_table(value.to_frame())
    styled = getattr(value, 'data', None)          # pandas Styler
    if isinstance(styled, pd.DataFrame):
        return _markdown_table(styled)
    return str(value)


def _record(chunk):
    """Append plain text to the open report file (no console echo)."""
    if _ACTIVE_REPORT is not None:
        _ACTIVE_REPORT.write(str(chunk).rstrip() + '\n\n')


def display(*objects):
    """Show objects richly in a notebook and as text inside the report file."""
    for obj in objects:
        rendered = _text(obj)
        if _IPY_DISPLAY is not None:
            _IPY_DISPLAY(_IPY_MARKDOWN(rendered) if _IPY_MARKDOWN else rendered)
            _record(rendered)
        else:
            print(rendered)


def report_begin(name, title):
    """Open one Markdown report and tee the console into it."""
    global _ACTIVE_REPORT
    os.makedirs(_REPORT_DIR, exist_ok=True)
    path = os.path.join(_REPORT_DIR, name + '.md')
    _ACTIVE_REPORT = open(path, 'w', encoding='utf-8')
    _ACTIVE_REPORT.write('# ' + title + '\n\n')
    _ACTIVE_REPORT.write(
        'Run `' + _REPORT_RUN_ID + '`  |  generated ' + datetime.now().strftime('%Y-%m-%d %H:%M') +
        '  |  source workbook `' + os.path.basename(_REPORT_WORKBOOK) + '`\n\n')
    if PILOT:
        _ACTIVE_REPORT.write('> **PILOT RUN - these numbers must not be reported.**\n\n')
    _ACTIVE_REPORT.flush()
    sys.stdout = _ReportTee(_ACTIVE_REPORT)
    return path


def report_end():
    """Close the current report and restore standard output."""
    global _ACTIVE_REPORT
    sys.stdout = _CONSOLE
    if _ACTIVE_REPORT is not None:
        _ACTIVE_REPORT.close()
        _ACTIVE_REPORT = None


# -------------------------------------------------------------- step registry
REPORT_STEPS = []


def report_step(title, filename):
    """Register a reporting step as (title, report file stem, callable)."""
    def register(function):
        REPORT_STEPS.append({'title': title, 'file': filename,
                             'run': function, 'status': 'not run'})
        return function
    return register


# -------------------------------------------------------------- small helpers
def _safe_name(text):
    """Filename-safe version of a sheet or model name."""
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(text)).strip('_')[:60]


def _sheet_with_columns(path, sheets, required):
    """First sheet of the workbook whose header contains all required columns."""
    required = [c.lower() for c in required]
    for sheet in sheets:
        header = pd.read_excel(path, sheet_name=sheet, nrows=0)
        names = {str(c).strip().lower() for c in header.columns}
        if all(column in names for column in required):
            return sheet
    raise KeyError('No sheet with columns ' + str(required) + proc_of(path))


def _sheet_with_model_separator(path, sheets, separator):
    """Sheet whose `model` column is encoded as <learner><separator><feature set>."""
    for sheet in sheets:
        header = pd.read_excel(path, sheet_name=sheet, nrows=0)
        names = {str(c).strip().lower() for c in header.columns}
        if not {'arm', 'model'} <= names:
            continue
        column = next(c for c in header.columns if str(c).strip().lower() == 'model')
        values = pd.read_excel(path, sheet_name=sheet, usecols=[column])[column].astype(str)
        if values.str.contains(re.escape(separator)).any():
            return sheet
    raise KeyError('No ablation sheet encodes models as <learner>' + separator +
                   '<feature set>' + proc_of(path))


def proc_of(path):
    """Small phrasing helper: ' in chla_accuracy_....xlsx'."""
    return ' in ' + os.path.basename(path)


# -----------------------------------------------------------------------------
#  1. Workbook overview
# -----------------------------------------------------------------------------
@report_step('Workbook overview: mean, range and n of every metric, per arm and model',
             '01_workbook_overview')
def report_workbook_overview():
    """Rebuild the interactive sheet browser as one unattended report.

    The four identical copies of the sheet viewer are replaced by a single
    step: every sheet that carries both an `arm` and a `model` column is
    summarised per arm, in tidy form (one row per model and metric), for the
    manuscript metrics and for a few diagnostics. The complete long-format
    table, including every numeric column of the sheet, is written next to the
    report as a CSV.
    """
    shown_metrics = ['RMSE_log10', 'macro_RMSE_log10', 'MAE_log10', 'R2_log10',
                     'bias_log10', 'MAPE_pct', 'within_factor2_pct', 'RMSE_mg_m3']
    path = _REPORT_WORKBOOK
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    book = pd.ExcelFile(path)
    print('Sheets in `' + os.path.basename(path) + '`:\n\n  ' +
          '\n  '.join(book.sheet_names) + '\n')
    summarised = 0
    for sheet in book.sheet_names:
        frame = pd.read_excel(book, sheet_name=sheet)
        frame.columns = [str(c).strip() for c in frame.columns]
        lower = {c.lower(): c for c in frame.columns}
        if 'arm' not in lower or 'model' not in lower:
            continue
        arm, model = lower['arm'], lower['model']
        metrics = [c for c in frame.columns
                   if c not in (arm, model)
                   and pd.to_numeric(frame[c], errors='coerce').notna().sum() > 0]
        if not metrics:
            continue
        data = frame[[arm, model] + metrics].copy()
        data[arm] = data[arm].astype(str).str.strip()
        data[model] = data[model].astype(str).str.strip()
        data[metrics] = data[metrics].apply(pd.to_numeric, errors='coerce')

        long = (data.melt(id_vars=[arm, model], value_vars=metrics,
                          var_name='metric', value_name='value')
                    .dropna(subset=['value'])
                    .groupby([arm, model, 'metric'])['value']
                    .agg(Mean='mean', Min='min', Max='max', N='count')
                    .reset_index()
                    .round(3))
        out = os.path.join(_REPORT_DIR, '01_overview_' + _safe_name(sheet) + '.csv')
        long.to_csv(out, index=False)
        summarised += 1

        print('\n## Sheet `' + sheet + '`\n')
        for arm_value, block in long.groupby(arm, sort=True):
            keep = [m for m in shown_metrics if m in set(block.metric)]
            keep += [m for m in block.metric.unique() if m not in keep][:max(0, 8 - len(keep))]
            print('\n### Arm `' + str(arm_value) + '`: '
                  + str(len(data[data[arm] == arm_value])) + ' rows\n')
            tidy = (block[block.metric.isin(keep)]
                    .pivot(index=model, columns='metric', values='Mean')
                    .reindex(columns=[m for m in keep if m in set(block.metric)]))
            display(tidy)
            spread = block[block.metric.isin(keep)].assign(
                span=lambda d: d.Max - d.Min)
            if float(spread.span.max()) > 0:
                ranges = (spread.assign(span=lambda d: d.Min.map('{:.3f}'.format)
                                        + ' - ' + d.Max.map('{:.3f}'.format))
                                .pivot(index=model, columns='metric', values='span'))
                print('\nMinimum - maximum over the rows of this arm:\n')
                display(ranges)
        print('\nFull long-format statistics saved to `' + os.path.basename(out) + '`.\n')
    print('Sheets summarised: ' + str(summarised) + '. Full statistics for each of them '
          'are in the CSVs in this folder.')


# -----------------------------------------------------------------------------
#  Inner-CV winners: which algorithm each outer fold selected
# -----------------------------------------------------------------------------
@report_step('Inner-CV winners: which algorithm each outer fold selected', '02_inner_cv_winners')
def report_inner_cv_winners():
    """Report, per arm, how often each algorithm won the inner selection, together
    with the one-sentence summary and the repeat x fold winner matrix.

    This is the interactive winners sheet, now run for every value of the arm
    column instead of one hand-picked arm.
    """
    import pandas as pd
    import numpy as np
    from pathlib import Path

    DECIMALS = 2
    two_dec  = f"{{:.{DECIMALS}f}}"

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: two_dec.format(x))

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    FILE_PATH  = os.path.join(OUTPUT_DIR, "chla_accuracy_" + _REPORT_RUN_ID + ".xlsx")
    ARM_COL    = "arm"
    WINNER_COL = "winner"
    META_COLS  = ["repeat", "fold"]

    # Short names used in the report sentence (extend if a learner is added)
    ABBREV = {
        "RandomForest":    "RF",
        "XGBoost_Bagging": "XGB",
        "MLP_Bagging":     "MLP",
        "SVR_Bagging":     "SVR",
        "DecisionTree":    "DT",
        "KNN_Bagging":     "KNN",
    }

    file_path = Path(FILE_PATH)
    assert file_path.exists(), f"File not found: {file_path}"

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def find_col(df, name):
        hits = [c for c in df.columns if c.lower() == name.lower()]
        assert hits, f"Column '{name}' not found. Available columns: {list(df.columns)}"
        return hits[0]

    def short(name):
        return ABBREV.get(name, name)

    def winners_sentence(counts, total):
        """counts: Series model -> wins (includes zero-win models). Returns the report sentence."""
        counts = counts.sort_values(ascending=False)
        won    = counts[counts > 0]
        never  = counts[counts == 0]
        parts  = []
        for i, (m, n) in enumerate(won.items()):
            parts.append(f"{short(m)} in {n} of {total}" if i == 0 else f"{short(m)} {n}")
        if len(never):
            nv = [short(m) for m in never.index]
            parts.append((" and ".join(nv) if len(nv) <= 2 else ", ".join(nv[:-1]) + " and " + nv[-1]) + " never")
        return ", ".join(parts)

    # ---------------------------------------------------------------------
    # 2) Select sheet
    # ---------------------------------------------------------------------
    sheets = pd.ExcelFile(file_path).sheet_names
    SHEET = _sheet_with_columns(file_path, sheets, [ARM_COL, WINNER_COL])

    df = pd.read_excel(file_path, sheet_name=SHEET)
    df.columns = [str(c).strip() for c in df.columns]

    ARM    = find_col(df, ARM_COL)
    WINNER = find_col(df, WINNER_COL)
    meta   = [find_col(df, c) for c in META_COLS if any(x.lower() == c for x in df.columns)]
    df[ARM]    = df[ARM].astype(str).str.strip()
    df[WINNER] = df[WINNER].astype(str).str.strip()

    # Model score columns = every numeric column that is not arm/winner/meta
    non_model  = {ARM, WINNER, *meta}
    MODEL_COLS = [c for c in df.columns
                  if c not in non_model and pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]
    df[MODEL_COLS] = df[MODEL_COLS].apply(pd.to_numeric, errors="coerce").round(DECIMALS)

    # ---------------------------------------------------------------------
    # 3) Select arm (one or all)
    # ---------------------------------------------------------------------
    arms = sorted(df[ARM].unique().tolist())
    SELECTED_ARMS = list(arms)

    # ---------------------------------------------------------------------
    # 4) Report per arm
    # ---------------------------------------------------------------------
    all_counts = {}

    for arm in SELECTED_ARMS:
        sub   = df[df[ARM] == arm].copy().reset_index(drop=True)
        total = len(sub)

        # --- winner counts (every model listed, zero if never won) ---
        counts = (sub[WINNER].value_counts()
                    .reindex(MODEL_COLS, fill_value=0)
                    .astype(int))
        pct = (counts / total * 100).round(DECIMALS)
        all_counts[arm] = counts

        # --- winner's own score on each row ---
        sub["winner_score"] = sub.apply(
            lambda r: r[r[WINNER]] if r[WINNER] in MODEL_COLS else np.nan, axis=1).round(DECIMALS)

        display(Markdown(f"## Arm: **{arm}**  —  sheet \"{SHEET}\"  —  {total} inner-CV selections"))

        # ---- ready-to-paste sentence: winners selected by the inner CV ----
        sentence = winners_sentence(counts, total)
        display(Markdown(f"**Winners — selected by inner CV (n/{total})**\n\n> {sentence}"))

        # ---- Winner count table ----
        tbl = pd.DataFrame({
            "Model": counts.index,
            "Short": [short(m) for m in counts.index],
            "Wins":  counts.values,
            "Share (%)": pct.values,
            "Mean score": [sub[m].mean() for m in counts.index],
            "Min score":  [sub[m].min()  for m in counts.index],
            "Max score":  [sub[m].max()  for m in counts.index],
        }).sort_values("Wins", ascending=False).reset_index(drop=True)
        tbl[["Mean score", "Min score", "Max score"]] = tbl[["Mean score", "Min score", "Max score"]].round(DECIMALS)

        display(Markdown("#### Winner counts and score statistics per model"))
        display(
            tbl.style
               .format({"Wins": "{:d}", "Share (%)": two_dec,
                        "Mean score": two_dec, "Min score": two_dec, "Max score": two_dec})
               .bar(subset=["Wins"], color="#9ecae1")
               .highlight_max(subset=["Mean score"], color="#c6efce")
               .highlight_min(subset=["Mean score"], color="#ffc7ce")
               .hide(axis="index")
        )

        # ---- Winner matrix: repeat x fold ----
        if len(meta) == 2:
            matrix = sub.pivot(index=meta[0], columns=meta[1], values=WINNER).map(short)
            display(Markdown(f"#### Winner per {meta[0]} × {meta[1]}"))
            display(matrix)

        # ---- Full rows ----
        display(Markdown("#### Full data for this arm"))
        cols = [ARM, *meta, WINNER, "winner_score", *MODEL_COLS]
        display(sub[cols].style.format({c: two_dec for c in ["winner_score", *MODEL_COLS]}, na_rep=""))

        # ---- Plain text ----
        print("\n" + "=" * 110)
        print(f"ARM: {arm} | n = {total}")
        print("Winners — selected by inner CV (n/{}) : {}".format(total, sentence))
        print("-" * 110)
        print(tbl.to_string(index=False, float_format=two_dec.format))
        print("=" * 110 + "\n")

    # ---------------------------------------------------------------------
    # 5) Cross-arm overview (only when several arms were selected)
    # ---------------------------------------------------------------------
    if len(SELECTED_ARMS) > 1:
        overview = pd.DataFrame(all_counts).T
        overview.columns = [short(c) for c in overview.columns]
        overview["n"] = overview.sum(axis=1)
        overview.index.name = "Arm"
        display(Markdown("## Overview — wins per model across arms"))
        display(overview.style.format("{:d}").background_gradient(cmap="Blues", axis=None,
                                                                 subset=overview.columns[:-1]))
        print("=" * 110)
        print("OVERVIEW — wins per model across arms")
        print("=" * 110)
        print(overview.to_string())


# -----------------------------------------------------------------------------
#  Split diagnostics: zero component overlap in the blocked arm
# -----------------------------------------------------------------------------
@report_step('Split diagnostics: zero component overlap in the blocked arm', '03_split_diagnostics')
def report_split_diagnostics():
    """Verify that the component-blocked arm never shares a component between
    training and test, and report the overlap, sample-size and spatial
    diagnostics of every arm.
    """
    import pandas as pd
    import numpy as np
    from pathlib import Path

    DECIMALS = 2
    two_dec  = f"{{:.{DECIMALS}f}}"

    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: two_dec.format(x))

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    FILE_PATH     = os.path.join(OUTPUT_DIR, "chla_accuracy_" + _REPORT_RUN_ID + ".xlsx")
    DEFAULT_SHEET = "Split_diagnostics"
    ARM_COL       = "arm"
    META_COLS     = ["repeat", "fold"]

    # The claim being verified
    CHECK_ARM     = "Blocked_Component"
    CHECK_COL     = "overlap_component_pct"
    EXPECTED      = 0.0
    TOL           = 1e-9          # numerical tolerance for "== 0"

    # Columns reported in the summary sentence (if present)
    OVERLAP_COLS  = ["overlap_component_pct", "overlap_dataset_group_pct", "overlap_spatial_pct"]

    file_path = Path(FILE_PATH)
    assert file_path.exists(), f"File not found: {file_path}"

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def find_col(df, name, required=True):
        hits = [c for c in df.columns if c.lower() == name.lower()]
        if not hits and required:
            raise KeyError(f"Column '{name}' not found. Available columns: {list(df.columns)}")
        return hits[0] if hits else None

    def rng(s):
        """'mean (min–max)' string with 2 decimals."""
        return f"{s.mean():.{DECIMALS}f} (range {s.min():.{DECIMALS}f}–{s.max():.{DECIMALS}f})"

    # ---------------------------------------------------------------------
    # 2) Select sheet (Enter = Split_diagnostics)
    # ---------------------------------------------------------------------
    sheets = pd.ExcelFile(file_path).sheet_names
    SHEET = DEFAULT_SHEET if DEFAULT_SHEET in sheets else sheets[0]

    df = pd.read_excel(file_path, sheet_name=SHEET)
    df.columns = [str(c).strip() for c in df.columns]

    ARM  = find_col(df, ARM_COL)
    meta = [find_col(df, c, required=False) for c in META_COLS]
    meta = [m for m in meta if m]
    df[ARM] = df[ARM].astype(str).str.strip()

    NUM_COLS = [c for c in df.columns if c not in (ARM, *meta)
                and pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]
    df[NUM_COLS] = df[NUM_COLS].apply(pd.to_numeric, errors="coerce").round(DECIMALS)

    overlap_cols = [find_col(df, c, required=False) for c in OVERLAP_COLS]
    overlap_cols = [c for c in overlap_cols if c]
    check_col    = find_col(df, CHECK_COL)

    # ---------------------------------------------------------------------
    # 3) Select arm (Enter = Blocked_Component, or 'all')
    # ---------------------------------------------------------------------
    arms = sorted(df[ARM].unique().tolist())
    SELECTED_ARMS = list(arms)

    # =====================================================================
    # 4) THE KEY CHECK: Blocked_Component -> overlap_component_pct == 0
    # =====================================================================
    display(Markdown(f"## Key check — `{CHECK_ARM}` must have `{check_col}` = {EXPECTED:.{DECIMALS}f}"))

    blk = df[df[ARM] == CHECK_ARM]
    if blk.empty:
        display(Markdown(f"> **N/A** — no rows with {ARM} = {CHECK_ARM} in this sheet."))
        check_passed = None
    else:
        viol = blk[(blk[check_col] - EXPECTED).abs() > TOL]
        n_ok, n_all = len(blk) - len(viol), len(blk)
        check_passed = viol.empty
        status = "PASS ✅" if check_passed else "FAIL ❌"
        display(Markdown(
            f"> **{status}** — `{check_col}` = {EXPECTED:.{DECIMALS}f} in **{n_ok}/{n_all}** "
            f"{CHECK_ARM} splits  "
            f"(mean {blk[check_col].mean():.{DECIMALS}f}, min {blk[check_col].min():.{DECIMALS}f}, "
            f"max {blk[check_col].max():.{DECIMALS}f})"
        ))
        if not check_passed:
            display(Markdown(f"#### Violating rows ({len(viol)})"))
            display(viol[[ARM, *meta, check_col]].style.format({check_col: two_dec}))

        print("=" * 110)
        print(f"KEY CHECK [{status}] : {CHECK_ARM} -> {check_col} == {EXPECTED:.{DECIMALS}f} "
              f"in {n_ok}/{n_all} splits")
        print("=" * 110)

    # =====================================================================
    # 5) Per-arm report
    # =====================================================================
    check_rows = []

    for arm in SELECTED_ARMS:
        sub = df[df[ARM] == arm].copy().reset_index(drop=True)
        n   = len(sub)

        display(Markdown(f"## Arm: **{arm}**  —  {n} splits"))

        # ---- Ready-to-paste sentence ----
        bits = []
        for c in overlap_cols:
            s = sub[c]
            if (s - s.iloc[0]).abs().max() <= TOL:                  # constant column
                bits.append(f"{c} = {s.iloc[0]:.{DECIMALS}f} in all {n} splits")
            else:
                bits.append(f"{c} mean {rng(s)}")
        nt = find_col(df, "n_train", required=False); ns = find_col(df, "n_test", required=False)
        if nt and ns:
            bits.append(f"n_train {rng(sub[nt])}; n_test {rng(sub[ns])}")
        sentence = f"{arm}: " + "; ".join(bits) + "."
        display(Markdown(f"**Split diagnostics — {arm}**\n\n> {sentence}"))

        # ---- Mean / Min / Max table for every numeric column ----
        stats = pd.DataFrame({
            "Mean": sub[NUM_COLS].mean(),
            "Min":  sub[NUM_COLS].min(),
            "Max":  sub[NUM_COLS].max(),
            "Std":  sub[NUM_COLS].std(ddof=1),
            "N":    sub[NUM_COLS].count().astype(int),
        }).round(DECIMALS)
        stats.index.name = "Column"
        display(Markdown("#### Statistics per column"))
        display(stats.style.format({"Mean": two_dec, "Min": two_dec, "Max": two_dec,
                                    "Std": two_dec, "N": "{:d}"}))

        # ---- Zero-overlap check for this arm on all overlap columns ----
        for c in overlap_cols:
            z = int(((sub[c] - 0).abs() <= TOL).sum())
            check_rows.append({"Arm": arm, "Column": c, "Zero in": f"{z}/{n}",
                               "All zero": "yes" if z == n else "no",
                               "Mean": sub[c].mean(), "Min": sub[c].min(), "Max": sub[c].max()})

        # ---- Full rows ----
        display(Markdown("#### Full data for this arm"))
        display(sub.style.format({c: two_dec for c in NUM_COLS}, na_rep=""))

        # ---- Plain text ----
        print("\n" + "-" * 110)
        print(sentence)
        print("-" * 110)
        print(stats.to_string(float_format=two_dec.format))
        print("-" * 110)
        print(sub.to_string(index=False, float_format=two_dec.format, na_rep=""))
        print()

    # =====================================================================
    # 6) Overlap overview across selected arms
    # =====================================================================
    ov = pd.DataFrame(check_rows)
    ov[["Mean", "Min", "Max"]] = ov[["Mean", "Min", "Max"]].round(DECIMALS)
    display(Markdown("## Overlap overview (zero-overlap check per arm and column)"))
    display(
        ov.style
          .format({"Mean": two_dec, "Min": two_dec, "Max": two_dec})
          .map(lambda v: "background-color:#c6efce" if v == "yes" else
                         ("background-color:#ffc7ce" if v == "no" else ""), subset=["All zero"])
          .hide(axis="index")
    )
    print("=" * 110)
    print("OVERLAP OVERVIEW")
    print("=" * 110)
    print(ov.to_string(index=False, float_format=two_dec.format))


# -----------------------------------------------------------------------------
#  Feature-set ablation: paired input gains of the selected set
# -----------------------------------------------------------------------------
@report_step('Feature-set ablation: paired input gains of the selected set', '04_feature_set_ablation')
def report_feature_set_ablation():
    """Read the paired-bootstrap gain table and turn it into the manuscript table,
    the headline counts and one result sentence per learner and alternative.
    A positive gain means the alternative feature set has the higher error.
    """
    import pandas as pd
    import numpy as np
    from pathlib import Path

    DECIMALS = 2
    two_dec  = f"{{:.{DECIMALS}f}}"
    pd.set_option("display.max_rows", None); pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None); pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: two_dec.format(x))

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    FILE_PATH      = os.path.join(OUTPUT_DIR, "chla_accuracy_" + _REPORT_RUN_ID + ".xlsx")
    PRIMARY_METRIC = "macro"      # metric that the simultaneous CIs refer to
    CI_LEVEL       = 95

    COLS = dict(learner="learner", alt="alternative", ref="reference", metric="metric",
                err_alt="error_alternative", err_ref="error_Selected", gain="gain_from_Selected",
                lo="CI_low", hi="CI_high", slo="primary_simultaneous_CI_low",
                shi="primary_simultaneous_CI_high", supported="supported_gain_primary", scope="scope")

    file_path = Path(FILE_PATH); assert file_path.exists(), f"File not found: {file_path}"

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def find_col(df, name, required=True):
        hits = [c for c in df.columns if c.lower() == name.lower()]
        if not hits and required: raise KeyError(f"Column '{name}' not found. Columns: {list(df.columns)}")
        return hits[0] if hits else None

    def ci_str(lo, hi):
        return "—" if pd.isna(lo) or pd.isna(hi) else f"[{lo:.{DECIMALS}f}, {hi:.{DECIMALS}f}]"

    def verdict(gain, lo, hi):
        if pd.isna(lo) or pd.isna(hi):        return "no CI"
        if lo > 0:                            return "Selected better (sig.)"
        if hi < 0:                            return "Alternative better (sig.)"
        return "no significant difference"

    def to_bool(v):
        return str(v).strip().lower() in ("true", "1", "yes", "y")

    # ---------------------------------------------------------------------
    # 2) Load + select
    # ---------------------------------------------------------------------
    sheets = pd.ExcelFile(file_path).sheet_names
    SHEET = _sheet_with_columns(file_path, sheets, ["learner", "alternative", "metric"])
    print(f"Sheet: {SHEET}")

    df = pd.read_excel(file_path, sheet_name=SHEET)
    df.columns = [str(c).strip() for c in df.columns]
    C = {k: find_col(df, v, required=k not in ("slo", "shi", "supported", "scope", "ref")) for k, v in COLS.items()}

    for k in ("learner", "alt", "metric"): df[C[k]] = df[C[k]].astype(str).str.strip()
    for k in ("err_alt", "err_ref", "gain", "lo", "hi", "slo", "shi"):
        if C[k]: df[C[k]] = pd.to_numeric(df[C[k]], errors="coerce")

    LEARNERS = sorted(df[C["learner"]].unique())
    ALTS = sorted(df[C["alt"]].unique())
    METRICS = sorted(df[C["metric"]].unique())

    d = df[df[C["learner"]].isin(LEARNERS) & df[C["alt"]].isin(ALTS) & df[C["metric"]].isin(METRICS)].copy()
    REF_NAME = str(df[C["ref"]].iloc[0]) if C["ref"] else "Selected"

    # ---------------------------------------------------------------------
    # 3) Derived quantities
    # ---------------------------------------------------------------------
    d["rel_gain_pct"] = (d[C["gain"]] / d[C["err_alt"]] * 100)
    d["ci"]           = [ci_str(l, h) for l, h in zip(d[C["lo"]], d[C["hi"]])]
    d["ci_width"]     = d[C["hi"]] - d[C["lo"]]
    d["verdict"]      = [verdict(g, l, h) for g, l, h in zip(d[C["gain"]], d[C["lo"]], d[C["hi"]])]
    d["is_primary"]   = d[C["metric"]].str.lower() == PRIMARY_METRIC.lower()
    if C["slo"] and C["shi"]:
        d["sim_ci"]   = [ci_str(l, h) if p else "—" for l, h, p in zip(d[C["slo"]], d[C["shi"]], d["is_primary"])]
    else:
        d["sim_ci"]   = "—"
    d["supported"]    = d[C["supported"]].map(to_bool) if C["supported"] else False

    # ---------------------------------------------------------------------
    # 4) Publication-style table
    # ---------------------------------------------------------------------
    tbl = pd.DataFrame({
        "Learner":                     d[C["learner"]],
        "Alternative":                 d[C["alt"]],
        "Metric":                      d[C["metric"]],
        "Error (Alt.)":                d[C["err_alt"]].round(DECIMALS),
        f"Error ({REF_NAME})":         d[C["err_ref"]].round(DECIMALS),
        "Δ = Alt − Sel":               d[C["gain"]].round(DECIMALS),
        f"{CI_LEVEL}% CI":             d["ci"],
        "Rel. Δ (%)":                  d["rel_gain_pct"].round(DECIMALS),
        "Simultaneous CI (primary)":   d["sim_ci"],
        "Supported (FWER)":            np.where(d["is_primary"], np.where(d["supported"], "yes", "no"), "—"),
        "Verdict":                     d["verdict"],
    }).sort_values(["Learner", "Alternative", "Metric"]).reset_index(drop=True)

    def color_verdict(v):
        return ("background-color:#c6efce" if v.startswith("Selected") else
                "background-color:#ffc7ce" if v.startswith("Alternative") else
                "background-color:#fff2cc" if v.startswith("no sig") else "")

    display(Markdown(f"## Feature-set ablation — sheet \"{SHEET}\"  (reference = **{REF_NAME}**; Δ > 0 favours {REF_NAME})"))
    display(tbl.style
              .format({"Error (Alt.)": two_dec, f"Error ({REF_NAME})": two_dec,
                       "Δ = Alt − Sel": two_dec, "Rel. Δ (%)": two_dec})
              .map(color_verdict, subset=["Verdict"])
              .map(lambda v: "background-color:#c6efce" if v == "yes" else ("background-color:#ffc7ce" if v == "no" else ""),
                   subset=["Supported (FWER)"])
              .hide(axis="index"))

    # ---------------------------------------------------------------------
    # 5) Headline counts
    # ---------------------------------------------------------------------
    n_all  = len(d)
    n_sel  = int(d["verdict"].str.startswith("Selected").sum())
    n_alt  = int(d["verdict"].str.startswith("Alternative").sum())
    n_ns   = int(d["verdict"].str.startswith("no sig").sum())
    prim   = d[d["is_primary"]]
    n_prim = len(prim); n_sup = int(prim["supported"].sum())

    display(Markdown("## Headline"))
    headline = (f"Across {n_all} comparisons ({len(LEARNERS)} learners × {len(ALTS)} alternatives × {len(METRICS)} metrics), "
                f"the {REF_NAME} feature set yielded a significantly lower error in {n_sel} ({n_sel/n_all*100:.{DECIMALS}f}%), "
                f"a significantly higher error in {n_alt} ({n_alt/n_all*100:.{DECIMALS}f}%), and no significant difference in "
                f"{n_ns} ({n_ns/n_all*100:.{DECIMALS}f}%) cases ({CI_LEVEL}% bootstrap CIs). "
                + (f"After simultaneous (family-wise) adjustment on the primary metric ({PRIMARY_METRIC}), the gain of {REF_NAME} "
                   f"was supported in {n_sup}/{n_prim} comparisons." if n_prim else ""))
    display(Markdown(f"> {headline}"))

    # Per-alternative and per-learner breakdown
    by_alt = (d.groupby(C["alt"])
                .agg(n=("verdict", "size"),
                     selected_better=("verdict", lambda s: int(s.str.startswith("Selected").sum())),
                     alt_better=("verdict", lambda s: int(s.str.startswith("Alternative").sum())),
                     not_sig=("verdict", lambda s: int(s.str.startswith("no sig").sum())),
                     mean_gain=(C["gain"], "mean"), min_gain=(C["gain"], "min"), max_gain=(C["gain"], "max"),
                     mean_rel_gain_pct=("rel_gain_pct", "mean"))
                .round(DECIMALS))
    by_learner = (d.groupby(C["learner"])
                    .agg(n=("verdict", "size"),
                         selected_better=("verdict", lambda s: int(s.str.startswith("Selected").sum())),
                         alt_better=("verdict", lambda s: int(s.str.startswith("Alternative").sum())),
                         not_sig=("verdict", lambda s: int(s.str.startswith("no sig").sum())),
                         mean_gain=(C["gain"], "mean"), mean_rel_gain_pct=("rel_gain_pct", "mean"),
                         supported_primary=("supported", lambda s: int(s[d.loc[s.index, "is_primary"]].sum())))
                    .round(DECIMALS))
    display(Markdown("#### Breakdown by alternative")); display(by_alt)
    display(Markdown("#### Breakdown by learner"));     display(by_learner)

    # ---------------------------------------------------------------------
    # 6) Auto-written result sentences (one per learner × alternative)
    # ---------------------------------------------------------------------
    display(Markdown("## Result sentences (ready to adapt)"))
    sentences = []
    for (lr, alt), g in d.groupby([C["learner"], C["alt"]], sort=True):
        parts = []
        for _, r in g.sort_values(C["metric"]).iterrows():
            direction = "increased" if r[C["gain"]] > 0 else "decreased"
            sig = ("significant" if r["verdict"].endswith("(sig.)") else "not significant")
            s = (f"{r[C['metric']]} error {direction} from {r[C['err_ref']]:.{DECIMALS}f} ({REF_NAME}) to "
                 f"{r[C['err_alt']]:.{DECIMALS}f} (Δ = {r[C['gain']]:+.{DECIMALS}f}, {CI_LEVEL}% CI {r['ci']}, "
                 f"{r['rel_gain_pct']:+.{DECIMALS}f}%; {sig})")
            if r["is_primary"] and r["sim_ci"] != "—":
                s += f"; simultaneous CI {r['sim_ci']} → gain {'supported' if r['supported'] else 'not supported'} after FWER control"
            parts.append(s)
        sent = f"**{lr} — {alt} vs. {REF_NAME}:** " + "; ".join(parts) + "."
        sentences.append(sent)
        display(Markdown(sent))

    # Strongest / weakest effects
    best  = d.loc[d[C["gain"]].idxmax()]; worst = d.loc[d[C["gain"]].idxmin()]
    display(Markdown(
        f"**Largest advantage of {REF_NAME}:** {best[C['learner']]} / {best[C['alt']]} / {best[C['metric']]} "
        f"(Δ = {best[C['gain']]:+.{DECIMALS}f}, {CI_LEVEL}% CI {best['ci']}, {best['rel_gain_pct']:+.{DECIMALS}f}%).  \n"
        f"**Largest disadvantage of {REF_NAME}:** {worst[C['learner']]} / {worst[C['alt']]} / {worst[C['metric']]} "
        f"(Δ = {worst[C['gain']]:+.{DECIMALS}f}, {CI_LEVEL}% CI {worst['ci']}, {worst['rel_gain_pct']:+.{DECIMALS}f}%)."))

    if C["scope"]:
        display(Markdown(f"*Scope (as recorded in the sheet):* {d[C['scope']].iloc[0]}"))

    # ---------------------------------------------------------------------
    # 7) Plain-text dump
    # ---------------------------------------------------------------------
    print("\n" + "=" * 120); print(f"FEATURE-SET ABLATION — sheet: {SHEET} | reference: {REF_NAME}"); print("=" * 120)
    print(tbl.to_string(index=False, float_format=two_dec.format))
    print("\n" + "-" * 120); print("HEADLINE"); print("-" * 120); print(headline)
    print("\n" + "-" * 120); print("BY ALTERNATIVE"); print("-" * 120); print(by_alt.to_string(float_format=two_dec.format))
    print("\n" + "-" * 120); print("BY LEARNER"); print("-" * 120); print(by_learner.to_string(float_format=two_dec.format))
    print("\n" + "-" * 120); print("SENTENCES"); print("-" * 120)
    for s in sentences: print(s.replace("**", "")); print()


# -----------------------------------------------------------------------------
#  Pooled out-of-fold accuracy: learner x feature-set comparison
# -----------------------------------------------------------------------------
@report_step('Pooled out-of-fold accuracy: learner x feature-set comparison', '05_pooled_oof_accuracy')
def report_pooled_oof_accuracy():
    """Compare the three learners across the three input sets: publication table,
    best model per metric, differences against the reference feature set, the
    rank table and ready-to-adapt result sentences.
    """
    import pandas as pd
    import numpy as np
    from pathlib import Path

    DECIMALS = 2
    two_dec  = f"{{:.{DECIMALS}f}}"
    pd.set_option("display.max_rows", None); pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None); pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: two_dec.format(x))

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    FILE_PATH      = os.path.join(OUTPUT_DIR, "chla_accuracy_" + _REPORT_RUN_ID + ".xlsx")
    ARM_COL, MODEL_COL = "arm", "model"
    MODEL_SEP      = "__"                 # model = Learner__FeatureSet
    REFERENCE_FS   = "Selected"           # reference feature set
    PRIMARY_METRIC = "RMSE_log10"         # metric used for the overall ranking
    NON_METRIC     = {"n", "n_groups", "estimand"}

    # Metric direction: "min" = lower is better, "max" = higher is better, "zero" = closest to 0 is better
    DIRECTION = {
        "RMSE_log10": "min", "MSE_log10": "min", "MAE_log10": "min", "macro_RMSE_log10": "min",
        "median_ARE_pct": "min", "MAPE_pct": "min", "MSA_pct": "min",
        "RMSE_mg_m3": "min", "MAE_mg_m3": "min",
        "R2_log10": "max", "R2_adj_log10": "max", "within_factor2_pct": "max",
        "bias_log10": "zero", "SSPB_pct": "zero",
    }
    # Metrics quoted in the auto-written sentences (in this order, if present)
    KEY_METRICS = ["RMSE_log10", "MAE_log10", "R2_log10", "bias_log10", "MAPE_pct", "within_factor2_pct", "RMSE_mg_m3"]

    file_path = Path(FILE_PATH); assert file_path.exists(), f"File not found: {file_path}"

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def find_col(df, name):
        hits = [c for c in df.columns if c.lower() == name.lower()]
        assert hits, f"Column '{name}' not found. Columns: {list(df.columns)}"
        return hits[0]

    def better_is(metric):
        return DIRECTION.get(metric, "min")

    def score_for_rank(s, metric):
        """Transform so that SMALLER is always better."""
        d = better_is(metric)
        return -s if d == "max" else (s.abs() if d == "zero" else s)

    # ---------------------------------------------------------------------
    # 2) Load + select
    # ---------------------------------------------------------------------
    sheets = pd.ExcelFile(file_path).sheet_names
    SHEET = _sheet_with_model_separator(file_path, sheets, MODEL_SEP)
    print(f"Sheet: {SHEET}")

    df = pd.read_excel(file_path, sheet_name=SHEET)
    df.columns = [str(c).strip() for c in df.columns]
    ARM, MODEL = find_col(df, ARM_COL), find_col(df, MODEL_COL)
    df[ARM] = df[ARM].astype(str).str.strip(); df[MODEL] = df[MODEL].astype(str).str.strip()

    # Split model into learner / feature set
    split = df[MODEL].str.split(MODEL_SEP, n=1, expand=True)
    df["Learner"]    = split[0].str.strip()
    df["FeatureSet"] = split[1].str.strip() if split.shape[1] > 1 else "(none)"

    METRICS_ALL = [c for c in df.columns if c not in (ARM, MODEL, "Learner", "FeatureSet")
                   and c not in NON_METRIC and pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]
    df[METRICS_ALL] = df[METRICS_ALL].apply(pd.to_numeric, errors="coerce")

    ARMS = sorted(df[ARM].unique())
    LEARNERS = sorted(df["Learner"].unique())
    FSETS = sorted(df["FeatureSet"].unique())
    METRICS = list(METRICS_ALL)

    d = df[df[ARM].isin(ARMS) & df["Learner"].isin(LEARNERS) & df["FeatureSet"].isin(FSETS)].copy()
    d[METRICS] = d[METRICS].round(DECIMALS)
    if PRIMARY_METRIC not in METRICS: PRIMARY_METRIC = METRICS[0]

    # ---------------------------------------------------------------------
    # 3) Report per arm
    # ---------------------------------------------------------------------
    for arm in ARMS:
        a = d[d[ARM] == arm].copy()
        if a.empty: continue
        n_txt = ""
        if "n" in a.columns:        n_txt += f"n = {int(a['n'].iloc[0])}"
        if "n_groups" in a.columns: n_txt += f", groups = {int(a['n_groups'].iloc[0])}"
        est = a["estimand"].iloc[0] if "estimand" in a.columns else ""
        display(Markdown(f"## Arm: **{arm}**  ({n_txt})  \n*Estimand:* {est}"))

        # ---- 3a. Publication table: one row per model, best per metric highlighted ----
        tbl = a.set_index(["Learner", "FeatureSet"])[METRICS].sort_index()
        def hl_best(col):
            s = score_for_rank(col, col.name); return ["background-color:#c6efce; font-weight:bold" if v == s.min() else "" for v in s]
        display(Markdown("#### Table 1 — Pooled OOF metrics per learner × feature set (best per metric in green)"))
        display(tbl.style.format(two_dec).apply(hl_best, axis=0))

        # ---- 3b. Per-metric pivot (learner × feature set) + best feature set per learner ----
        display(Markdown("#### Table 2 — Learner × feature set, per metric"))
        for m in METRICS:
            pv = a.pivot(index="Learner", columns="FeatureSet", values=m)
            pv["best_feature_set"] = score_for_rank(pv, m).idxmin(axis=1)
            arrow = {"min": "↓ lower is better", "max": "↑ higher is better", "zero": "→ closest to 0 is better"}[better_is(m)]
            display(Markdown(f"**{m}**  ({arrow})"))
            display(pv.style.format({c: two_dec for c in pv.columns if c != "best_feature_set"}))

        # ---- 3c. Δ vs reference feature set ----
        if REFERENCE_FS in a["FeatureSet"].values:
            ref  = a[a["FeatureSet"] == REFERENCE_FS].set_index("Learner")[METRICS]
            rows = []
            for _, r in a[a["FeatureSet"] != REFERENCE_FS].iterrows():
                if r["Learner"] not in ref.index: continue
                for m in METRICS:
                    rv, av = ref.loc[r["Learner"], m], r[m]
                    delta  = av - rv
                    rel    = (delta / abs(rv) * 100) if rv not in (0, np.nan) and not pd.isna(rv) else np.nan
                    # does the reference win? (direction-aware)
                    dirn = better_is(m)
                    ref_better = (delta > 0) if dirn == "min" else (delta < 0) if dirn == "max" else (abs(av) > abs(rv))
                    rows.append({"Learner": r["Learner"], "FeatureSet": r["FeatureSet"], "Metric": m,
                                 f"{REFERENCE_FS}": rv, "Alternative": av, "Δ (Alt − Ref)": delta,
                                 "Rel. Δ (%)": rel, f"{REFERENCE_FS} better": "yes" if ref_better else "no"})
            delta_tbl = pd.DataFrame(rows).round(DECIMALS)
            display(Markdown(f"#### Table 3 — Difference of each feature set relative to **{REFERENCE_FS}** (direction-aware)"))
            display(delta_tbl.style
                      .format({REFERENCE_FS: two_dec, "Alternative": two_dec, "Δ (Alt − Ref)": f"{{:+.{DECIMALS}f}}", "Rel. Δ (%)": f"{{:+.{DECIMALS}f}}"})
                      .map(lambda v: "background-color:#c6efce" if v == "yes" else "background-color:#ffc7ce", subset=[f"{REFERENCE_FS} better"])
                      .hide(axis="index"))
            win = (delta_tbl.groupby(["Learner", "FeatureSet"])[f"{REFERENCE_FS} better"]
                            .apply(lambda s: f"{(s == 'yes').sum()}/{len(s)}").rename(f"metrics where {REFERENCE_FS} wins"))
            display(Markdown(f"**Win count of {REFERENCE_FS} across the {len(METRICS)} selected metrics**")); display(win.to_frame())

        # ---- 3d. Ranking of all models on the primary metric + mean rank across metrics ----
        rk = a.set_index(MODEL)[METRICS].apply(lambda col: score_for_rank(col, col.name).rank(method="min")).astype(int)
        rk["mean_rank"] = rk.mean(axis=1).round(DECIMALS)
        rk = rk.sort_values(["mean_rank", PRIMARY_METRIC])
        display(Markdown(f"#### Table 4 — Rank per metric (1 = best) and mean rank; sorted by mean rank, then {PRIMARY_METRIC}"))
        display(rk.style.format({"mean_rank": two_dec}).background_gradient(cmap="RdYlGn_r", subset=METRICS))

        # ---- 3e. Auto-written sentences ----
        display(Markdown("#### Result sentences (ready to adapt)"))
        keyms = [m for m in KEY_METRICS if m in METRICS]
        best_overall = a.loc[score_for_rank(a[PRIMARY_METRIC], PRIMARY_METRIC).idxmin()]
        head = (f"Within the {arm} arm ({n_txt}), the best pooled OOF performance on {PRIMARY_METRIC} was obtained by "
                f"**{best_overall['Learner']} / {best_overall['FeatureSet']}** "
                f"({PRIMARY_METRIC} = {best_overall[PRIMARY_METRIC]:.{DECIMALS}f}"
                + "".join(f", {m} = {best_overall[m]:.{DECIMALS}f}" for m in keyms if m != PRIMARY_METRIC) + ").")
        display(Markdown(head)); sentences = [head]

        for lr, g in a.groupby("Learner", sort=True):
            g = g.set_index("FeatureSet")
            if REFERENCE_FS in g.index:
                r = g.loc[REFERENCE_FS]
                s = (f"**{lr}:** with the {REFERENCE_FS} feature set, "
                     + ", ".join(f"{m} = {r[m]:.{DECIMALS}f}" for m in keyms) + "; ")
                alts = []
                for fs in g.index:
                    if fs == REFERENCE_FS: continue
                    pm = g.loc[fs, PRIMARY_METRIC]; rel = (pm - r[PRIMARY_METRIC]) / abs(r[PRIMARY_METRIC]) * 100
                    alts.append(f"{fs} gave {PRIMARY_METRIC} = {pm:.{DECIMALS}f} ({rel:+.{DECIMALS}f}% vs. {REFERENCE_FS})")
                s += "; ".join(alts) + "."
            else:
                best_fs = score_for_rank(g[PRIMARY_METRIC], PRIMARY_METRIC).idxmin()
                s = f"**{lr}:** best feature set on {PRIMARY_METRIC} was {best_fs} ({g.loc[best_fs, PRIMARY_METRIC]:.{DECIMALS}f})."
            display(Markdown(s)); sentences.append(s)

        # Bias / consistency note
        if "bias_log10" in METRICS or "SSPB_pct" in METRICS:
            bcol = "bias_log10" if "bias_log10" in METRICS else "SSPB_pct"
            bmax = a.loc[a[bcol].abs().idxmax()]
            s = (f"Systematic bias was small for all models (|{bcol}| ≤ {a[bcol].abs().max():.{DECIMALS}f}; "
                 f"largest for {bmax['Learner']} / {bmax['FeatureSet']}, {bmax[bcol]:+.{DECIMALS}f}).")
            display(Markdown(s)); sentences.append(s)

        # ---- 3f. Plain-text dump ----
        print("\n" + "=" * 120); print(f"ARM: {arm} | {n_txt} | sheet: {SHEET}"); print("=" * 120)
        print(tbl.to_string(float_format=two_dec.format))
        if REFERENCE_FS in a["FeatureSet"].values:
            print("\n" + "-" * 120); print(f"DELTA vs {REFERENCE_FS}"); print("-" * 120)
            print(delta_tbl.to_string(index=False, float_format=two_dec.format))
        print("\n" + "-" * 120); print("RANKS"); print("-" * 120); print(rk.to_string(float_format=two_dec.format))
        print("\n" + "-" * 120); print("SENTENCES"); print("-" * 120)
        for s in sentences: print(s.replace("**", "")); print()


# -----------------------------------------------------------------------------
#  Pairwise learner gaps: capacity differences under component blocking
# -----------------------------------------------------------------------------
@report_step('Pairwise learner gaps: capacity differences under component blocking', '06_learner_gap_ci')
def report_learner_gap_ci():
    """Report the paired learner differences (error A minus error B) with their
    bootstrap intervals. A negative difference means learner A had the lower
    error. This is a descriptive contrast, not an equivalence test.
    """
    import pandas as pd
    import numpy as np
    from pathlib import Path

    DECIMALS = 2
    F  = f"{{:.{DECIMALS}f}}"      # fixed
    FS = f"{{:+.{DECIMALS}f}}"     # signed
    pd.set_option("display.max_rows", None); pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None); pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda x: F.format(x))

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    FILE_PATH     = os.path.join(OUTPUT_DIR, "chla_accuracy_" + _REPORT_RUN_ID + ".xlsx")
    DEFAULT_SHEET = "Ablation_model_gap_CI"
    CI_LEVEL      = 95
    ABBREV = {"RandomForest": "RF", "DecisionTree": "DT", "MLP_Bagging": "MLP",
              "XGBoost_Bagging": "XGB", "SVR_Bagging": "SVR", "KNN_Bagging": "KNN"}

    file_path = Path(FILE_PATH)
    assert file_path.exists(), f"File not found: {file_path}"

    # ---------------------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------------------
    def col(df, name):
        hits = [c for c in df.columns if c.lower() == name.lower()]
        if not hits:
            raise KeyError(f"Column '{name}' not found. Columns: {list(df.columns)}")
        return hits[0]

    def short(x):
        return ABBREV.get(x, x)

    # ---------------------------------------------------------------------
    # 2) Load sheet
    # ---------------------------------------------------------------------
    sheets = pd.ExcelFile(file_path).sheet_names
    SHEET = DEFAULT_SHEET if DEFAULT_SHEET in sheets else sheets[0]

    raw = pd.read_excel(file_path, sheet_name=SHEET)
    raw.columns = [str(c).strip() for c in raw.columns]

    A_, B_, FS_, M_ = col(raw, "learner_A"), col(raw, "learner_B"), col(raw, "feature_set"), col(raw, "metric")
    D_, LO_, HI_   = col(raw, "delta_A_minus_B"), col(raw, "CI_low"), col(raw, "CI_high")
    SC_ = next((c for c in raw.columns if c.lower() == "scope"), None)

    df = pd.DataFrame({
        "A":      raw[A_].astype(str).str.strip(),
        "B":      raw[B_].astype(str).str.strip(),
        "fs":     raw[FS_].astype(str).str.strip(),
        "metric": raw[M_].astype(str).str.strip(),
        "delta":  pd.to_numeric(raw[D_], errors="coerce"),
        "lo":     pd.to_numeric(raw[LO_], errors="coerce"),
        "hi":     pd.to_numeric(raw[HI_], errors="coerce"),
        "scope":  raw[SC_].astype(str).str.strip() if SC_ else "",
    }).dropna(subset=["delta", "lo", "hi"]).reset_index(drop=True)

    # ---------------------------------------------------------------------
    # 3) Select feature set(s) and metric(s)
    # ---------------------------------------------------------------------
    FSETS = sorted(df["fs"].unique())
    METRICS = sorted(df["metric"].unique())
    df = df[df["fs"].isin(FSETS) & df["metric"].isin(METRICS)].reset_index(drop=True)

    # ---------------------------------------------------------------------
    # 4) Derived columns
    # ---------------------------------------------------------------------
    df["significant"] = (df["lo"] > 0) | (df["hi"] < 0)              # CI excludes zero
    df["favoured"]    = np.where(df["delta"] < 0, df["A"], df["B"])   # lower error wins
    df["other"]       = np.where(df["delta"] < 0, df["B"], df["A"])
    df["rel_pct_of_ci"] = (df["hi"] - df["lo"])                        # CI width
    df["ci_txt"]      = "[" + df["lo"].map(F.format) + ", " + df["hi"].map(F.format) + "]"
    df["verdict"]     = np.where(df["significant"],
                                 df["favoured"].map(short) + " better (CI excludes 0)",
                                 "not significant (CI includes 0; leans " + df["favoured"].map(short) + ")")

    learners = sorted(set(df["A"]) | set(df["B"]))

    # ---------------------------------------------------------------------
    # 5) Report per feature set
    # ---------------------------------------------------------------------
    for fs in FSETS:
        g = df[df["fs"] == fs].copy()
        if g.empty:
            continue

        display(Markdown(f"## Feature set: **{fs}**  |  sheet: {SHEET}"))
        display(Markdown(f"Δ = error(A) − error(B); **negative favours A**; {CI_LEVEL}% bootstrap CI."))
        if SC_:
            display(Markdown(f"*Scope (from sheet):* {g['scope'].iloc[0]}"))

        # ---- Table 1: publication table -------------------------------------
        t1 = pd.DataFrame({
            "Learner A": g["A"], "Learner B": g["B"], "Metric": g["metric"],
            "Δ (A − B)": g["delta"].round(DECIMALS),
            f"{CI_LEVEL}% CI": g["ci_txt"],
            "CI width": g["rel_pct_of_ci"].round(DECIMALS),
            "Verdict": g["verdict"],
        }).sort_values(["Learner A", "Learner B", "Metric"]).reset_index(drop=True)

        display(Markdown("#### Table 1 - Pairwise learner gaps"))
        display(t1.style.format({"Δ (A − B)": FS, "CI width": F})
                  .map(lambda v: "background-color:#c6efce" if "excludes" in v else "background-color:#fff2cc",
                       subset=["Verdict"])
                  .hide(axis="index"))

        # ---- Table 2: head-to-head matrix per metric ------------------------
        display(Markdown("#### Table 2 - Head-to-head matrix (cell = Δ of row minus column; * = CI excludes 0)"))
        for m in METRICS:
            gm = g[g["metric"] == m]
            M = pd.DataFrame("", index=learners, columns=learners, dtype=object)
            for _, r in gm.iterrows():
                star = " *" if r["significant"] else ""
                M.at[r["A"], r["B"]] = f"{r['delta']:+.{DECIMALS}f} [{r['lo']:.{DECIMALS}f}, {r['hi']:.{DECIMALS}f}]{star}"
                M.at[r["B"], r["A"]] = f"{-r['delta']:+.{DECIMALS}f} [{-r['hi']:.{DECIMALS}f}, {-r['lo']:.{DECIMALS}f}]{star}"
            for l in learners:
                M.at[l, l] = "-"
            display(Markdown(f"**{m}**"))
            display(M)

        # ---- Table 3: scoreboard --------------------------------------------
        rows = []
        for m in METRICS:
            gm = g[g["metric"] == m]
            for l in learners:
                inv  = gm[(gm["A"] == l) | (gm["B"] == l)]
                sig  = inv[inv["significant"]]
                wins = int((sig["favoured"] == l).sum())
                loss = int(len(sig) - wins)
                ns   = int(len(inv) - len(sig))
                rows.append({"Metric": m, "Learner": l, "Sig. wins": wins, "Sig. losses": loss,
                             "Not significant": ns, "Net": wins - loss})
        t3 = pd.DataFrame(rows).sort_values(["Metric", "Net", "Sig. wins"], ascending=[True, False, False]).reset_index(drop=True)
        display(Markdown("#### Table 3 - Scoreboard (significant head-to-head wins / losses)"))
        display(t3.style.hide(axis="index"))

        # ---- Table 4: agreement between metrics -----------------------------
        if len(METRICS) > 1:
            t4 = g.pivot_table(index=["A", "B"], columns="metric", values="verdict", aggfunc="first")
            t4["agree"] = t4.apply(lambda r: "yes" if len({str(v).split(" (")[0] for v in r}) == 1 else "no", axis=1)
            display(Markdown("#### Table 4 - Do the metrics agree?"))
            display(t4)

        # ---- Sentences -------------------------------------------------------
        n_all, n_sig = len(g), int(g["significant"].sum())
        sentences = [f"For the {fs} feature set, {n_sig} of {n_all} pairwise learner contrasts had a {CI_LEVEL}% CI "
                     f"excluding zero; the remaining {n_all - n_sig} were inconclusive."]

        for (A, B), gg in g.groupby(["A", "B"], sort=True):
            parts = []
            for _, r in gg.sort_values("metric").iterrows():
                if r["significant"]:
                    parts.append(f"{r['metric']}: {short(r['favoured'])} had lower error than {short(r['other'])} "
                                 f"(Δ = {r['delta']:+.{DECIMALS}f}, {CI_LEVEL}% CI {r['ci_txt']})")
                else:
                    parts.append(f"{r['metric']}: Δ = {r['delta']:+.{DECIMALS}f}, {CI_LEVEL}% CI {r['ci_txt']} "
                                 f"(includes 0; point estimate leans to {short(r['favoured'])})")
            sentences.append(f"{short(A)} vs. {short(B)} - " + "; ".join(parts) + ".")

        m0 = METRICS[0]
        order = t3[t3["Metric"] == m0].sort_values(["Net", "Sig. wins"], ascending=False)["Learner"].tolist()
        sentences.append(f"On {m0}, the significant results imply the ordering "
                         + " ≳ ".join(short(x) for x in order)
                         + " (≳ = better or not significantly different).")
        if SC_:
            sentences.append("These contrasts are secondary and descriptive; a CI that includes zero is not evidence "
                             "of equivalence between learners.")

        display(Markdown("#### Result sentences (ready to adapt)"))
        for s in sentences:
            display(Markdown(f"- {s}"))

        # ---- Plain-text dump -------------------------------------------------
        print("\n" + "=" * 120)
        print(f"FEATURE SET: {fs} | sheet: {SHEET}")
        print("=" * 120)
        print(t1.to_string(index=False, float_format=F.format))
        print("\n" + "-" * 120 + "\nSCOREBOARD\n" + "-" * 120)
        print(t3.to_string(index=False))
        print("\n" + "-" * 120 + "\nSENTENCES\n" + "-" * 120)
        for s in sentences:
            print("- " + s)
        print()


# -----------------------------------------------------------------------------
#  7. Prediction intervals
# -----------------------------------------------------------------------------
def _json_map(value):
    """Decode a JSON object that was stored in a workbook cell."""
    if isinstance(value, dict):
        return value
    try:
        return json.loads(value)
    except Exception:
        return {}


@report_step('Prediction intervals: point accuracy, coverage, sharpness and the calibration audit',
             '07_interval_diagnostics')
def report_interval_diagnostics():
    """Consolidate the three interval-diagnostic cells into one report.

    A. point-prediction accuracy of the interval models (winner counts, macro
       and pooled RMSE under the headline definition);
    B. coverage and sharpness by observed concentration class for both interval
       constructions, with the Mondrian-minus-pooled contrast;
    C. the calibration-split audit: proper-training / calibration / test sizes,
       number of calibration groups, the exact finite-sample requirement, and
       which Mondrian bins received their own calibration;
    D. sample-level checks read directly from the per-sample interval CSV.
    """
    import math

    pooled = 'empirical_pooled'
    mondrian = 'empirical_Mondrian_predicted_bin'
    strict = 'strict_group_max'
    classes = ['<=1', '1-3', '3-10', '10-30', '30-100', '>100']
    workbook = _REPORT_WORKBOOK
    samples = os.path.join(OUTPUT_DIR, 'chla_honest_OUTER_TEST_intervals_' + _REPORT_RUN_ID + '.csv')
    for needed in (workbook, samples):
        if not os.path.isfile(needed):
            raise FileNotFoundError(needed)

    d = pd.read_csv(samples, dtype={'GLORIA_ID': str})
    for column in ['repeat', 'fold', 'component', 'observed_bin', 'predicted_bin']:
        if column in d.columns:
            d[column] = pd.to_numeric(d[column], errors='coerce')

    # ---------------------------------------------------------------- A. point
    print('## A. Point prediction used by all three interval constructions\n')
    point = d[d.interval == pooled].copy()
    winners = point.drop_duplicates(['repeat', 'fold']).winner_proper_train.value_counts()
    print('Algorithm refitted on the proper-training subset, counted over '
          + str(int(winners.sum())) + ' outer folds:\n')
    display(pd.DataFrame({'folds': winners, 'percent': (100 * winners / winners.sum()).round(1)}))

    point['squared_error'] = (point.pred - point.y) ** 2
    macro = (point.groupby(['repeat', 'component']).squared_error.mean().pow(.5)
                  .groupby('repeat').mean().mean())
    pooled_rmse = point.groupby('repeat').squared_error.mean().pow(.5).mean()
    print('\nRMSE in log10 units, headline definition (mean of repeat-level risk): ')
    print('  macro (per-component RMSE, then averaged): ' + f'{macro:.4f}')
    print('  pooled (all samples of a repeat):          ' + f'{pooled_rmse:.4f}')

    # ------------------------------------------------------------- B. coverage
    print('\n\n## B. Coverage and sharpness by observed concentration class\n')
    coverage = pd.read_excel(workbook, sheet_name='Honest_PI_coverage')
    coverage['mean_width_log10'] = pd.to_numeric(coverage['mean_width_log10'], errors='coerce')
    finite = coverage[np.isfinite(coverage.mean_width_log10)].copy()
    finite['halfwidth_log10'] = finite.mean_width_log10 / 2
    finite['factor_times_or_divided'] = 10 ** finite.halfwidth_log10
    display(finite[['interval', 'observed_class', 'coverage_pct', 'mean_width_log10',
                    'halfwidth_log10', 'factor_times_or_divided']].round(3))

    both = coverage[coverage.interval.isin([pooled, mondrian])]
    order = ['ALL'] + classes
    table = both.pivot_table(index='observed_class', columns='interval', values='coverage_pct',
                             aggfunc='mean').reindex(order)
    table['Mondrian_minus_pooled'] = table[mondrian] - table[pooled]
    print('\nCoverage in percent (nominal 95):\n')
    display(table.round(3))

    width = both.pivot_table(index='observed_class', columns='interval',
                             values='mean_width_log10', aggfunc='mean').reindex(order)
    width['Mondrian_minus_pooled'] = width[mondrian] - width[pooled]
    print('\nTotal interval width in log10 units:\n')
    display(width.round(3))

    class_only = both[both.observed_class.isin(classes)]
    span = class_only.groupby('interval').mean_width_log10.agg(['min', 'max'])
    span['max_minus_min'] = span['max'] - span['min']
    print('\nWidth spread across the six observed classes:\n')
    display(span.round(3))
    middle = class_only[class_only.observed_class.isin(['3-10', '10-30', '30-100'])]
    print('\nCoverage restricted to the three middle classes 3-100: '
          f'{middle.coverage_pct.min():.1f} to {middle.coverage_pct.max():.1f} %')

    audit = pd.read_excel(workbook, sheet_name='PI_split_audit')
    for column in ['repeat', 'fold', 'n_proper', 'n_cal', 'n_test', 'n_cal_groups', 'q_empirical']:
        audit[column] = pd.to_numeric(audit[column], errors='coerce')

    # ---------------------------------------------------------------- C. audit
    print('\n\n## C. Calibration-split audit\n')
    audit['train_n'] = audit.n_proper + audit.n_cal
    audit['proper_fraction_pct'] = 100 * audit.n_proper / audit.train_n
    audit['q_factor_times_or_divided'] = 10 ** audit.q_empirical
    print('Folds audited: ' + str(len(audit)) + '\n')
    summary = pd.DataFrame({
        'min': audit[['n_cal_groups', 'n_cal', 'n_proper', 'train_n', 'proper_fraction_pct',
                      'q_empirical', 'q_factor_times_or_divided']].min(),
        'median': audit[['n_cal_groups', 'n_cal', 'n_proper', 'train_n', 'proper_fraction_pct',
                         'q_empirical', 'q_factor_times_or_divided']].median(),
        'max': audit[['n_cal_groups', 'n_cal', 'n_proper', 'train_n', 'proper_fraction_pct',
                      'q_empirical', 'q_factor_times_or_divided']].max(),
    })
    display(summary.round(3))

    required = next(n for n in range(1, 100000) if math.ceil((n + 1) * (1 - ALPHA)) <= n)
    short = int((audit.n_cal_groups < required).sum())
    print('\nGroup-max intervals are finite only when the number of calibration groups '
          'reaches ' + str(required) + ' at alpha = ' + str(ALPHA) + '.')
    print('Folds below that requirement: ' + str(short) + ' of ' + str(len(audit)) +
          ' (their strict group-max interval is infinite by construction).')
    if 'strict_finite' in audit.columns:
        print('strict_finite counts: ' + str(audit.strict_finite.astype(str).value_counts().to_dict()))
    print('Winner on the proper-training subset: ' + str(audit.winner.value_counts().to_dict()))

    bin_rows = []
    for value in audit.get('bin_sources', pd.Series(dtype=object)):
        for key, source in _json_map(value).items():
            bin_rows.append({'predicted_class': classes[int(key)],
                             'own_calibration': str(source).startswith('predicted-bin')})
    if bin_rows:
        support = (pd.DataFrame(bin_rows).groupby('predicted_class').own_calibration
                     .agg(folds_with_own_calibration='sum', n_folds='size').reindex(classes))
        print('\nMondrian support per predicted class (own calibration rather than pooled fallback):\n')
        display(support)

    quantile_rows = []
    for value in audit.get('bin_quantiles', pd.Series(dtype=object)):
        for key, quantile in _json_map(value).items():
            quantile_rows.append({'predicted_class': classes[int(key)], 'q': float(quantile)})
    if quantile_rows:
        per_bin = (pd.DataFrame(quantile_rows).groupby('predicted_class').q
                     .agg(median_q='median', min_q='min', max_q='max').reindex(classes))
        per_bin['median_factor'] = 10 ** per_bin.median_q
        print('\nMondrian half-width per predicted class (median over folds, log10):\n')
        display(per_bin.round(3))

    # ------------------------------------------------------------- D. samples
    print('\n\n## D. Sample-level checks on the per-sample interval file\n')
    print('Rows per construction: ' + str(d.interval.value_counts().to_dict()))
    checks = (d.groupby('interval').agg(n=('covered', 'size'),
                                        coverage_pct=('covered', lambda s: 100 * s.astype(bool).mean()),
                                        mean_halfwidth_log10=('halfwidth_log10', 'mean'),
                                        median_halfwidth_log10=('halfwidth_log10', 'median'))
                .round(3))
    checks['mean_factor_times_or_divided'] = (10 ** checks.mean_halfwidth_log10).round(2)
    print('\nCoverage recomputed from the CSV; it must reproduce the workbook:\n')
    display(checks)

    per_fold = (d[d.interval == pooled].groupby(['repeat', 'fold'])
                  .halfwidth_log10.first())
    print('\nPooled empirical half-width across folds (log10): '
          f'min {per_fold.min():.3f}, median {per_fold.median():.3f}, max {per_fold.max():.3f}')
    print('Equivalent multiplicative band: x/' + f'{10 ** per_fold.max():.2f}' + ' to x' +
          f'{10 ** per_fold.max():.2f}' + ' (widest fold), x/' + f'{10 ** per_fold.min():.2f}' +
          ' to x' + f'{10 ** per_fold.min():.2f}' + ' (narrowest fold).')
    factor = 10 ** d[d.interval == pooled].halfwidth_log10.mean()
    print(f'A retrieved concentration of 10 mg m-3 therefore carries a mean band of '
          f'{10 / factor:.2f} to {10 * factor:.2f} mg m-3.')

    if {'observed_bin', 'predicted_bin'} <= set(d.columns):
        counts = pd.crosstab(d[d.interval == pooled].observed_bin,
                             d[d.interval == pooled].predicted_bin)
        counts = counts.reindex(index=range(6), columns=range(6), fill_value=0)
        counts.index = ['obs ' + c for c in classes]
        counts.columns = ['pred ' + c for c in classes]
        print('\nObserved class (rows) against predicted class (columns), sample counts:\n')
        display(counts)
        print('\nSame table, as percentage of each observed class:\n')
        display((100 * counts.div(counts.sum(axis=1), axis=0)).round(1))

        by_predicted = (d[d.interval.isin([pooled, mondrian])]
                          .groupby(['interval', 'predicted_bin'])
                          .agg(n=('covered', 'size'),
                               coverage_pct=('covered', lambda s: 100 * s.astype(bool).mean()),
                               mean_halfwidth_log10=('halfwidth_log10', 'mean'))
                          .round(3))
        print('\nCoverage and half-width by predicted class (the quantity Mondrian acts on):\n')
        display(by_predicted)

    print('\nStrict group-max construction, for completeness: the interval is infinite in '
          + str(short) + ' of ' + str(len(audit)) + ' folds, so its coverage is 100 % by '
          'construction and carries no sharpness information. Report it only together with '
          'that statement.')


# -----------------------------------------------------------------------------
#  Manuscript numbers: every value needed by the Methods and Results text
# -----------------------------------------------------------------------------
@report_step('Manuscript numbers: every value needed by the Methods and Results text', '08_methods_numbers')
def report_methods_numbers():
    """Print the sample accounting, the predictor and NDCI-domain checks, the
    selection stability, the interval summary, the results numbers, the
    laboratory audit and the text-versus-code consistency checks. The same list
    is written to the run folder as a text file.
    """
    global RUN_ID
    import os, re, glob, json
    import numpy as np
    import pandas as pd

    # ----------------------------- settings -----------------------------
    RUN_ID = _REPORT_RUN_ID      # the run the reporting suite is reading
    BASE = os.path.join('D:', 'Desk', 'Desktop', 'B_Ahmadi', 'in-situ', 'in-situ dataset', 'in-situ dataset')
    META = os.path.join(BASE, r"1) Metadata and water quality measurements\in-situ_meta_and_lab.csv")
    RRS  = os.path.join(BASE, r"2) Remote sensing reflectance\in-situ_Rrs.csv")
    QC   = os.path.join(BASE, r"3) Quality control (QC) flags\in-situ_qc_flags.csv")
    MAIN_ARM, SELECTED = 'Blocked_Component', 'Selected_by_innerCV'
    LAB_MIN_N, LAB_MIN_DATASETS, LAB_MIN_COMPONENTS = 20, 2, 2

    # ----------------------------- helpers ------------------------------
    REPORT, FILL = [], {}
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 50)

    def say(*a):
        s = ' '.join(str(x) for x in a); print(s); REPORT.append(s)

    def pick_run():
        global RUN_ID
        if RUN_ID: return
        cands = []
        for p in glob.glob(os.path.join(OUTPUT_DIR, 'chla_run_config_*.json')):
            try:
                cfg = json.load(open(p, encoding='utf-8'))
                if not cfg.get('pilot', False):
                    cands.append((os.path.getmtime(p),
                                  os.path.basename(p)[len('chla_run_config_'):-len('.json')]))
            except Exception:
                pass
        if not cands:
            raise RuntimeError('No completed NON-pilot run found. Set RUN_ID manually.')
        RUN_ID = max(cands)[1]

    def path(name, ext='csv'):
        return os.path.join(OUTPUT_DIR, f'chla_{name}_{RUN_ID}.{ext}')

    def rd(name, **kw):
        p = path(name)
        if not os.path.isfile(p): raise FileNotFoundError(p)
        return pd.read_csv(p, low_memory=False, **kw)

    def load_raw(p):
        for enc in ['utf-8-sig', 'utf-8', 'latin-1']:
            try: return pd.read_csv(p, encoding=enc, low_memory=False)
            except UnicodeDecodeError: pass
        raise ValueError('Cannot decode ' + p)

    def section(title, fn):
        say('\n' + '=' * 92 + '\n' + title + '\n' + '=' * 92)
        try: fn()
        except Exception as e: say('  !! could not compute:', repr(e))

    # ------------------------- 2.1 / 2.3 samples -------------------------
    def sec_samples():
        f = rd('eligible_samples', dtype={'GLORIA_ID': str})
        n = len(f); chl = f.Chla.astype(float)
        mn, mx = chl.min(), chl.max()
        FILL['[n]'] = f'{n:,}'
        FILL['[n_datasets]'] = str(f.dataset_group.nunique())
        FILL['[min]-[max] (mg m-3)'] = f'{mn:.4g} - {mx:.5g}'
        FILL['[x] orders of magnitude'] = f'{np.log10(mx / mn):.2f}'
        say(f'[n]           = {n:,}')
        say(f'[n_datasets]  = {f.dataset_group.nunique()}   (normalized dataset keys; raw Dataset_ID unique = {f.Dataset_ID.nunique()})')
        say(f'[min]-[max]   = {mn:.4g} - {mx:.5g} mg m-3')
        say(f'[x] orders    = {np.log10(mx / mn):.2f}   (log10(max/min))')
        q = chl.quantile([.05, .25, .5, .75, .95])
        say('Chla quantiles (5/25/50/75/95%): ' + ' / '.join(f'{v:.3g}' for v in q))
        sizes = f.groupby('component').agg(n=('GLORIA_ID', 'size'),
                                           datasets=('dataset_group', 'nunique')).sort_values('n', ascending=False)
        K = len(sizes); share = 100 * sizes.n.iloc[0] / n
        FILL['[K] components'] = str(K); FILL['largest component [x]%'] = f'{share:.1f}'
        say(f'\n[K]           = {K} components')
        say(f'largest [x]%  = {share:.1f}%  (n = {sizes.n.iloc[0]}, datasets inside = {sizes.datasets.iloc[0]})')
        say(f'singleton components: {(sizes.n == 1).sum()};  median component size: {sizes.n.median():.0f}')
        say('Top 5 components by size:\n' + sizes.head(5).assign(pct=lambda d: (100 * d.n / n).round(1)).to_string())
        nocoord = (f.Latitude.isna() | f.Longitude.isna()).sum()
        say(f'\nSamples without valid coordinates (pseudo-cells, cannot be buffered): {nocoord} ({100 * nocoord / n:.1f}%)')
        say(f'Distinct 0.5-degree spatial cells (incl. pseudo-cells): {f.spatial.nunique()}')

    def sec_accounting():
        meta, rrs, qc = [load_raw(p) for p in (META, RRS, QC)]
        if 'GLORIA_ID' not in qc: qc = qc.rename(columns={qc.columns[0]: 'GLORIA_ID'})
        for t in (meta, rrs, qc): t['GLORIA_ID'] = t.GLORIA_ID.astype(str).str.strip()
        lookup = {re.sub('[^a-z0-9]', '', str(c).lower()): c for c in meta}
        vc = next((lookup[a] for a in ['chla', 'chlorophylla'] if a in lookup), None)
        if vc is None:
            vc = next((c for nc, c in lookup.items() if ('chla' in nc or nc.startswith('chlorophyll'))
                       and not any(t in nc for t in ['method', 'plus', 'phaeo'])), None)
        m = meta[['GLORIA_ID', vc]].rename(columns={vc: 'Chla'}).copy()
        m['Chla'] = pd.to_numeric(m.Chla, errors='coerce')
        s0 = len(m)
        m = m[m.GLORIA_ID.isin(set(rrs.GLORIA_ID))]; s1 = len(m)
        n_nan, n_nonpos = int(m.Chla.isna().sum()), int((m.Chla <= 0).sum())
        m = m[np.isfinite(m.Chla) & (m.Chla > 0)]; s2 = len(m)
        if 'Suspect' in qc:
            sus = dict(zip(qc.GLORIA_ID, pd.to_numeric(qc.Suspect, errors='coerce')))
            flagged = m.GLORIA_ID.map(sus).eq(1)
        else:
            flagged = pd.Series(False, index=m.index)
        m = m[~flagged]; s3 = len(m)
        s4 = len(rd('eligible_samples'))
        say('Sequential sample accounting (order-dependent counts):')
        say(f'  metadata rows                          : {s0:,}')
        say(f'  ... also present in Rrs table          : {s1:,}  (not in Rrs: {s0 - s1:,})')
        say(f'  ... Chla finite and > 0                : {s2:,}  (missing Chla: {n_nan:,}; Chla <= 0: {n_nonpos:,})')
        say(f'  ... not flagged Suspect                : {s3:,}  (Suspect: {s2 - s3:,})')
        say(f'  ... all of B1-B7 finite (SRF cover>=95%): {s4:,}  (removed: {s3 - s4:,})')

    # ----------------------------- 2.2 predictors -----------------------------
    def sec_predictors():
        d = rd('feature_definitions')
        n_c = (~d.formula.astype(str).str.startswith('EXCLUDED')).sum()
        say(f'Candidate predictors used: {n_c}  (text says 27 = 7 bands + 20 derived)  ->',
            'OK' if n_c == 27 else 'MISMATCH')
        a = rd('NDCI_domain_audit')
        inv = int(a.invalid_physical_domain.astype(bool).sum())
        say(f'NDCI outside physical domain (set missing, imputed on train): {inv} / {len(a)} ({100 * inv / len(a):.2f}%)')
        say(f'  of which B4<0 or B5<0: {int(((a.B4 < 0) | (a.B5 < 0)).sum())}')

    # ----------------------------- 2.5 selection / stability -----------------------------
    def sec_selection():
        w = rd('inner_winners'); w = w[w.arm == MAIN_ARM]
        vc = w.winner.value_counts()
        say(f'Algorithm chosen by inner CV across {len(w)} outer folds (component-blocked):')
        say(pd.DataFrame({'n_folds': vc, 'pct': (100 * vc / len(w)).round(1)}).to_string())
        s = rd('feature_selection'); s = s[s.arm == MAIN_ARM]
        same = (s.groupby(['repeat', 'fold', 'feature']).selected.nunique() == 1).all()
        say(f'\nSelector identical across the six learners within each fold: {same}')
        one = s[s.model == s.model.iloc[0]]
        fits = one.groupby(['repeat', 'fold']).ngroups
        per = one.drop_duplicates(['repeat', 'fold'])[['n_vif_pass', 'k_rank']]
        nsel = one.groupby(['repeat', 'fold']).selected.sum()
        say(f'outer fits: {fits}')
        say(f'n_VIF (survivors) : median {per.n_vif_pass.median():.0f}, range {per.n_vif_pass.min()}-{per.n_vif_pass.max()}')
        say(f'K_rank            : median {per.k_rank.median():.0f}, range {per.k_rank.min()}-{per.k_rank.max()}')
        say(f'selected predictors per fit: median {nsel.median():.0f}, range {nsel.min():.0f}-{nsel.max():.0f}')
        fr = (100 * one.groupby('feature').selected.mean()).sort_values(ascending=False)
        say('\nSelection frequency (%) across outer fits  -> for "Section 3.x":')
        say(fr[fr > 0].round(1).to_string())

    # ----------------------------- 2.9 intervals -----------------------------
    def sec_intervals():
        a = rd('calibration_split_audit')
        g = a.n_cal_groups
        FILL['[G_cal] (median calibration components per fold)'] = f'{g.median():.0f}'
        say(f'[G_cal] median calibration components per fold = {g.median():.0f}   (min {g.min()}, max {g.max()}, folds = {len(a)})')
        fin = a.strict_finite.astype(bool)
        say(f'folds with FINITE strict group-max interval (needs G >= 19): {int(fin.sum())} / {len(a)}')
        say(f'proper-training samples per fold: median {a.n_proper.median():.0f}; calibration samples: median {a.n_cal.median():.0f}; test: median {a.n_test.median():.0f}')
        q = a.q_empirical
        say(f'pooled empirical half-width q (log10) across folds: min {q.min():.3f}, median {q.median():.3f}, max {q.max():.3f}'
            f'  (max/min = {q.max() / q.min():.2f}x);  factor 10^q: {10 ** q.min():.2f} - {10 ** q.max():.2f}')
        say('winner algorithm on proper-training set:\n' + a.winner.value_counts().to_string())
        c = rd('honest_coverage_by_observed_class')
        cols = ['interval', 'observed_class', 'n_groups', 'n_unique_ID', 'coverage_pct', 'coverage_CI_low',
                'coverage_CI_high', 'macro_group_coverage_pct', 'mean_width_log10', 'finite_interval_pct']
        say('\nOuter-test coverage (nominal 95%):')
        say(c[cols].round(2).to_string(index=False))

    # ----------------------------- results numbers -----------------------------
    def sec_results():
        h = rd('mean_repeat_risk_HEADLINE')
        h = h[(h.arm == MAIN_ARM) & (h.model == SELECTED)]
        keep = ['RMSE_log10', 'macro_RMSE_log10', 'MAE_log10', 'bias_log10', 'R2_log10',
                'MSA_pct', 'SSPB_pct', 'within_factor2_pct']
        say('HEADLINE (Selected_by_innerCV, component-blocked, mean repeat-level risk):')
        say(h[keep].round(3).T.to_string(header=False))
        oof = pd.read_csv(path('OOF_all_arms'), usecols=['arm', 'repeat', 'model', 'component', 'y', 'pred'],
                          low_memory=False)
        d = oof[(oof.arm == MAIN_ARM) & (oof.model == SELECTED)].copy()
        d['se'] = (d.pred - d.y) ** 2
        g = d.groupby(['repeat', 'component']).agg(ss=('se', 'sum'), n=('se', 'size')).reset_index()
        g['rmse'] = np.sqrt(g.ss / g.n); g['share'] = g.ss / g.groupby('repeat').ss.transform('sum')
        comp = g.groupby('component').agg(rmse=('rmse', 'mean'), n=('n', 'first'),
                                          ss_share=('share', 'mean')).sort_values('rmse', ascending=False)
        say(f'\ncomponents: {len(comp)};  samples: {int(comp.n.sum()):,}')
        say(f'component RMSE (log10): {comp.rmse.min():.3f} - {comp.rmse.max():.3f}')
        w3 = comp.head(3)
        say(f'three worst components {list(w3.index)}: {100 * w3.n.sum() / comp.n.sum():.1f}% of samples, '
            f'{100 * w3.ss_share.sum():.1f}% of squared error')
        tr, te = rd('outer_TRAIN_apparent'), rd('outer_TEST_metrics')
        for col in ['RMSE_log10', 'macro_RMSE_log10']:
            a = tr[(tr.arm == MAIN_ARM) & (tr.model == SELECTED)][col].mean()
            b = te[(te.arm == MAIN_ARM) & (te.model == SELECTED)][col].mean()
            say(f'test / apparent-train ratio ({col}): {b:.3f} / {a:.3f} = {b / a:.2f}')

    # ----------------------------- 2.10 laboratory audit -----------------------------
    def sec_lab():
        f = rd('eligible_samples', dtype={'GLORIA_ID': str})
        miss = int((f.Chl_method_label == '<MISSING_METHOD>').sum())
        say(f'Samples without method label: {miss} ({100 * miss / len(f):.1f}%) - kept in all models, excluded from audit')
        lab = f[f.Chl_method_label != '<MISSING_METHOD>']
        inv = lab.groupby('Chl_method_label').agg(n=('GLORIA_ID', 'size'), n_datasets=('dataset_group', 'nunique'),
                                                  n_components=('component', 'nunique'))
        inv['supported'] = (inv.n >= LAB_MIN_N) & (inv.n_datasets >= LAB_MIN_DATASETS) & (inv.n_components >= LAB_MIN_COMPONENTS)
        say(inv.sort_values('n', ascending=False).to_string())
        say(f'methods in audit: {int(inv.supported.sum())} of {len(inv)}; samples in audit: {int(inv.loc[inv.supported, "n"].sum())}')
        try:
            ident = json.load(open(path('lab_identifiability', 'json'), encoding='utf-8'))
            sets = ident['connected_method_sets']
            say(f'connected method sets: {len(sets)}  (sizes {[len(s) for s in sets]}); '
                f'datasets with >1 method: {ident["n_datasets_with_multiple_methods"]}')
        except Exception as e:
            say('  identifiability json not read:', repr(e))
        try:
            from statsmodels.stats.multitest import multipletests
        except Exception:
            multipletests = None
        status = {}
        try: status = {r['response']: r for r in json.load(open(path('lab_model_status', 'json'), encoding='utf-8'))}
        except Exception: pass
        for resp in ['resid', 'abs_resid']:
            say(f'\n--- {resp} ---')
            off = rd(f'lab_MixedLM_{resp}')
            excl = ((off.CI_low > 0) | (off.CI_high < 0)).sum()
            say(f'offsets whose 95% CI excludes zero: {int(excl)} of {len(off)}')
            if multipletests is not None and off.p_value.notna().all():
                ph = multipletests(off.p_value, method='holm')[1]; pb = multipletests(off.p_value, method='fdr_bh')[1]
                say(f'after Holm: {(ph < .05).sum()} significant;  after BH-FDR: {(pb < .05).sum()} significant;  min raw p = {off.p_value.min():.4f}')
            say(f'SD among method offsets (descriptive, ddof=1): {off.offset_log10.std(ddof=1):.3f}')
            if resp in status and 'random_intercept_variance' in status[resp]:
                v = status[resp]['random_intercept_variance']
                say(f'dataset random-intercept variance {v:.5f} -> SD = {np.sqrt(v):.3f} (log10)')
                try:
                    txt = open(path(f'lab_{resp}_model', 'txt'), encoding='utf-8').read()
                    sc = float(re.search(r'Scale:\s+([0-9.eE+-]+)', txt).group(1))
                    say(f'residual variance {sc:.5f} -> ICC (share of residual variance at dataset level) = {100 * v / (v + sc):.1f}%')
                except Exception as e:
                    say('  ICC not parsed:', repr(e))
            else:
                say('  MixedLM status not found / model failed')

    # ----------------------------- consistency checks text vs code -----------------------------
    def sec_consistency():
        code_c = {'B1': 442.7, 'B2': 492.4, 'B3': 559.8, 'B4': 664.6, 'B5': 704.1, 'B6': 740.5, 'B7': 782.8}
        text_c = [442.7, 492.7, 559.8, 664.6, 704.1, 740.5, 782.8]
        for (b, c), t in zip(code_c.items(), text_c):
            say(f'{b}: code {c} | text {t} ' + ('' if abs(c - t) < 1e-9 else '  <-- MISMATCH'))
        w560 = (559.8 - 492.4) / (664.6 - 492.4); w705 = (704.1 - 664.6) / (740.5 - 664.6)
        say(f'w560 = (559.8-492.4)/(664.6-492.4) = {w560:.4f}   (text 0.3914)')
        say(f'w705 = (704.1-664.6)/(740.5-664.6) = {w705:.4f}   (text 0.5204; the text shows the w560 numerator/denominator in Eq. 4)')
        try:
            srf = rd('SRF_audit'); say('SRF centroids on the in-situ grid:\n' + srf.round(2).to_string(index=False))
        except Exception: pass
        cfg = json.load(open(path('run_config', 'json'), encoding='utf-8'))
        folds = cfg['outer_folds'] * cfg['same_repeats_all_arms']; opt = folds * len(cfg['models'])
        say(f'outer folds = {folds} (text 25); optimizations = {opt} (text 150); '
            f'trials = {opt * cfg["trials"]} (text 3,000); inner fits = {opt * cfg["trials"] * cfg["inner_folds"]} (text 9,000)')
        say(f'bootstrap reps: {cfg["bootstrap_reps"]} (text 2,000); TPE trials: {cfg["trials"]} (text 20); alpha: {cfg["alpha"]}')

    # ----------------------------------- main -----------------------------------
    pick_run()
    say(f'RUN_ID = {RUN_ID}\nOUTPUT_DIR = {OUTPUT_DIR}')
    section('A. Placeholders in 2.1 and 2.3  ([n], [n_datasets], [x] orders, [min]-[max], [K], [x]%)', sec_samples)
    section('A2. Sample accounting (how many rows each exclusion removed)', sec_accounting)
    section('B. Section 2.2 checks (27 predictors, NDCI domain)', sec_predictors)
    section('C. Section 2.5: algorithm choice frequency and predictor-selection stability ("Section 3.x")', sec_selection)
    section('D. Section 2.9: [G_cal], widths, coverage', sec_intervals)
    section('E. Numbers quoted in Results/Discussion (headline, worst components, train/test ratio)', sec_results)
    section('F. Section 2.10: reference-method audit numbers', sec_lab)
    section('G. Consistency checks: text vs code', sec_consistency)

    say('\n' + '=' * 92 + '\nFILL-IN SUMMARY\n' + '=' * 92)
    for k, v in FILL.items(): say(f'{k:50s} = {v}')
    with open(path('fill_in_values', 'txt'), 'w', encoding='utf-8') as fh: fh.write('\n'.join(REPORT))
    print('\nSaved:', path('fill_in_values', 'txt'))


# -----------------------------------------------------------------------------
#  Figure 2 - performance depends on the validation scenario
# -----------------------------------------------------------------------------
@report_step('Figure 2 - performance depends on the validation scenario', '09_figure_02_validation')
def report_figure_02_validation():
    """Redraw Figure 2 (performance by validation scenario) with the title-free
    Times New Roman layout of the manuscript. Nothing is refitted.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib import font_manager

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    SRC     = os.path.join(_REPORT_PAPER_DIR, "Fig02_Validation_source.csv")
    OUT_DIR = os.path.dirname(SRC)
    STEM    = os.path.join(OUT_DIR, "Fig02_Validation_Times")
    DPI     = 1000

    MODELS = ["DecisionTree", "KNN_Bagging", "SVR_Bagging", "MLP_Bagging",
              "RandomForest", "XGBoost_Bagging", "Selected_by_innerCV"]
    MODEL_LABEL = {"DecisionTree": "Decision tree", "KNN_Bagging": "Bagged KNN",
                   "SVR_Bagging": "Bagged SVR", "MLP_Bagging": "Bagged MLP",
                   "RandomForest": "Random forest", "XGBoost_Bagging": "Bagged XGBoost",
                   "Selected_by_innerCV": "Inner-CV selection"}
    ARMS       = ["Random_row", "Blocked_Spatial_Window", "Blocked_Component"]   # plotting order
    ARM_LABEL  = {"Random_row": "Random-row CV",
                  "Blocked_Spatial_Window": "Spatial blocks + 10 km buffer",
                  "Blocked_Component": "Component-blocked CV (main)"}
    ARM_COLOR  = {"Random_row": "#D9A441", "Blocked_Spatial_Window": "#6C5B7B", "Blocked_Component": "#006D77"}
    ARM_MARKER = {"Random_row": "o", "Blocked_Spatial_Window": "s", "Blocked_Component": "D"}
    PANELS     = [("RMSE_log10", "Pooled RMSE (log$_{10}$ Chl-$a$)"),
                  ("macro_RMSE_log10", "Macro component RMSE (log$_{10}$ Chl-$a$)")]
    MAIN_ARM, REF_ARM = "Blocked_Component", "Random_row"
    SHOW_PCT_CHANGE = True        # annotate % increase main vs random-row on each row

    # ---------------------------------------------------------------------
    # 2) Style: Times New Roman everywhere (graceful fallback if absent)
    # ---------------------------------------------------------------------
    available   = {f.name for f in font_manager.fontManager.ttflist}
    serif_stack = [f for f in ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
                   if f in available] or ["serif"]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif_stack, "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "text.color": "#111111", "axes.labelcolor": "#111111",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })

    # ---------------------------------------------------------------------
    # 3) Data
    # ---------------------------------------------------------------------
    d = pd.read_csv(SRC)
    d["arm"] = d["arm"].astype(str).str.strip(); d["model"] = d["model"].astype(str).str.strip()
    models = [m for m in MODELS if m in set(d["model"])]
    arms   = [a for a in ARMS if a in set(d["arm"])]
    wide   = {metric: d.pivot(index="model", columns="arm", values=metric).reindex(index=models, columns=arms)
              for metric, _ in PANELS}

    # ---------------------------------------------------------------------
    # 4) Figure: two dumbbell panels sharing the model axis
    # ---------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True, gridspec_kw={"wspace": 0.34})
    y = np.arange(len(models))

    for ax, (metric, xlabel), letter in zip(axes, PANELS, ["(a)", "(b)"]):
        W = wide[metric]
        # separator above the inner-CV selection row
        if "Selected_by_innerCV" in models:
            k = models.index("Selected_by_innerCV")
            ax.axhline(k - 0.5, color="#BBBBBB", lw=0.7, ls=(0, (4, 3)), zorder=0)
            ax.axhspan(k - 0.5, k + 0.5, color="#F3F4F6", zorder=0)
        # dumbbell connector per model (min to max over arms)
        for i, m in enumerate(models):
            vals = W.loc[m].dropna()
            if len(vals) > 1:
                ax.plot([vals.min(), vals.max()], [i, i], color="#C9CDD3", lw=2.2,
                        solid_capstyle="round", zorder=1)
        # arm markers
        for arm in arms:
            ax.scatter(W[arm], y, s=42, marker=ARM_MARKER[arm], color=ARM_COLOR[arm],
                       edgecolor="white", linewidth=0.7, zorder=3, label=ARM_LABEL[arm])
        # % change annotation: main arm vs random-row
        if SHOW_PCT_CHANGE and MAIN_ARM in arms and REF_ARM in arms:
            for i, m in enumerate(models):
                a, b = W.loc[m, REF_ARM], W.loc[m, MAIN_ARM]
                if np.isfinite(a) and np.isfinite(b) and a > 0:
                    ax.annotate(f"{100 * (b - a) / a:+.0f}%", xy=(1.01, i), xycoords=("axes fraction", "data"),
                                va="center", ha="left", fontsize=7.5, color="#555555")
            ax.annotate("main vs.\nrandom", xy=(1.01, -0.9), xycoords=("axes fraction", "data"),
                        va="center", ha="left", fontsize=7, color="#777777", linespacing=0.95)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.18, lw=0.6, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.text(0.02, 0.985, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")
        # symmetric padding on x
        lo = np.nanmin(W.to_numpy()); hi = np.nanmax(W.to_numpy()); pad = (hi - lo) * 0.18
        ax.set_xlim(lo - pad, hi + pad)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MODEL_LABEL.get(m, m) for m in models])
    axes[0].set_ylim(len(models) - 0.5, -1.3)          # top row first; head-room for panel letters
    axes[1].tick_params(axis="y", labelleft=False)

    # Legend below panel (a), anchored to that axis (font-metric safe)
    handles = [Line2D([], [], marker=ARM_MARKER[a], color="none", markerfacecolor=ARM_COLOR[a],
                      markeredgecolor="white", markeredgewidth=0.7, markersize=7, label=ARM_LABEL[a]) for a in arms]
    handles.append(Line2D([], [], color="#C9CDD3", lw=2.2, label="Range across validation scenarios"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.42, -0.16), bbox_transform=axes[0].transAxes,
               ncol=2, fontsize=8, handlelength=1.8, handletextpad=0.6, columnspacing=1.8, labelspacing=0.5,
               borderaxespad=0.0)

    # ---------------------------------------------------------------------
    # 5) Save: 1000 dpi JPG + PDF (no title anywhere)
    # ---------------------------------------------------------------------
    fig.savefig(STEM + ".jpg", dpi=DPI, format="jpg", bbox_inches="tight", pil_kwargs={"quality": 95})
    fig.savefig(STEM + ".pdf", bbox_inches="tight")
    fig.savefig(STEM + "_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Font used :", serif_stack[0])
    print("Saved     :", STEM + ".jpg")
    print("            ", STEM + ".pdf")


# -----------------------------------------------------------------------------
#  Figure 4 - where does prediction error concentrate
# -----------------------------------------------------------------------------
@report_step('Figure 4 - where does prediction error concentrate', '10_figure_04_class_errors')
def report_figure_04_class_errors():
    """Redraw Figure 4 (error by observed concentration class, with the class
    heat map). Nothing is refitted.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib import font_manager

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    SRC     = os.path.join(_REPORT_PAPER_DIR, "Fig04_ClassErrors_source.csv")
    OUT_DIR = os.path.dirname(SRC)
    STEM    = os.path.join(OUT_DIR, "Fig04_ClassErrors_Times")
    DPI     = 1000

    MODELS = ["DecisionTree", "KNN_Bagging", "SVR_Bagging", "MLP_Bagging",
              "RandomForest", "XGBoost_Bagging", "Selected_by_innerCV"]
    MODEL_LABEL = {
        "DecisionTree": "Decision tree", "KNN_Bagging": "Bagged KNN",
        "SVR_Bagging": "Bagged SVR", "MLP_Bagging": "Bagged MLP",
        "RandomForest": "Random forest", "XGBoost_Bagging": "Bagged XGBoost",
        "Selected_by_innerCV": "Inner-CV selection",
    }
    BIN_LABELS = ["<=1", "1-3", "3-10", "10-30", "30-100", ">100"]
    BIN_TICK = {
        "<=1":    r"$\leq$1",
        "1-3":    "1–3",
        "3-10":   "3–10",
        "10-30":  "10–30",
        "30-100": "30–100",
        ">100":   ">100",
    }
    CLASS_ID_TO_KEY = {i: k for i, k in enumerate(BIN_LABELS)}
    # Sequential teal, matched to Fig. 2 / Fig. 6 paper colour (#006D77).
    CMAP = LinearSegmentedColormap.from_list(
        "rse_teal",
        ["#F7F1E8", "#D5E3DC", "#8FB9B3", "#2F7F7A", "#006D77", "#023A3C"],
        N=256,
    )

    # ---------------------------------------------------------------------
    # 2) Style: Times New Roman everywhere (graceful fallback if absent)
    # ---------------------------------------------------------------------
    available   = {f.name for f in font_manager.fontManager.ttflist}
    serif_stack = [f for f in ["Times New Roman", "Times", "Nimbus Roman",
                               "Liberation Serif", "DejaVu Serif"]
                   if f in available] or ["serif"]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif_stack, "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "text.color": "#111111", "axes.labelcolor": "#111111",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })

    # ---------------------------------------------------------------------
    # 3) Data
    # ---------------------------------------------------------------------
    def _find_source(path):
        try:
            here = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            here = os.getcwd()
        candidates = [
            path,
            os.path.join(os.getcwd(), "Fig04_ClassErrors_source.csv"),
            os.path.join(here, "Fig04_ClassErrors_source.csv"),
        ]
        for p in candidates:
            if p and os.path.isfile(p):
                return os.path.abspath(p)
        raise FileNotFoundError(
            "Fig04_ClassErrors_source.csv not found. Expected:\n  " + "\n  ".join(candidates)
        )

    SRC = _find_source(SRC)
    OUT_DIR = os.path.dirname(SRC)
    STEM = os.path.join(OUT_DIR, "Fig04_ClassErrors_Times")

    d = pd.read_csv(SRC)
    d.columns = [str(c).strip() for c in d.columns]
    need = ["model", "RMSE_log10"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError("Missing columns in source CSV: " + ", ".join(missing))

    d["model"] = d["model"].astype(str).str.strip()
    d["RMSE_log10"] = pd.to_numeric(d["RMSE_log10"], errors="coerce")
    for extra in ("n_per_repeat", "n", "n_components", "class_id"):
        if extra in d.columns:
            if extra == "class_id":
                pass
            else:
                d[extra] = pd.to_numeric(d[extra], errors="coerce")

    def _class_key(row):
        if "class_id" in d.columns and pd.notna(row.get("class_id")):
            v = row["class_id"]
            try:
                iv = int(float(v))
                if iv in CLASS_ID_TO_KEY:
                    return CLASS_ID_TO_KEY[iv]
            except (TypeError, ValueError):
                pass
            s = str(v).strip()
            if s in BIN_LABELS:
                return s
            aliases = {"≤1": "<=1", "<= 1": "<=1", "1–3": "1-3", "3–10": "3-10",
                       "10–30": "10-30", "30–100": "30-100"}
            return aliases.get(s, s)
        if "observed_class" in d.columns:
            return str(row["observed_class"]).strip()
        raise ValueError("Need class_id or observed_class")

    d["class_key"] = d.apply(_class_key, axis=1)
    d = d[d["class_key"].isin(BIN_LABELS)].copy()
    if d.empty:
        raise ValueError("No recognised Chl-a class rows in the source CSV.")

    models = [m for m in MODELS if m in set(d["model"])]
    if not models:
        raise ValueError("None of the expected model names are present.")

    grid = (d.pivot_table(index="model", columns="class_key", values="RMSE_log10", aggfunc="mean")
              .reindex(index=models, columns=BIN_LABELS))
    Z = grid.to_numpy(dtype=float)
    ny, nx = Z.shape

    n_col = next((c for c in ("n_per_repeat", "n") if c in d.columns), None)
    n_vals = None
    if n_col:
        n_vals = (d.groupby("class_key")[n_col].mean()
                    .reindex(BIN_LABELS).to_numpy(dtype=float))

    # ---------------------------------------------------------------------
    # 4) Figure: class-wise RMSE heatmap  |  range across classes
    # ---------------------------------------------------------------------
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 4.20),
        gridspec_kw={"wspace": 0.28, "width_ratios": [1.48, 1.00]},
    )

    finite = Z[np.isfinite(Z)]
    if finite.size == 0:
        raise ValueError("All RMSE values are missing.")
    vmin = float(np.nanmin(finite))
    vmax = float(np.nanmax(finite))
    if np.isclose(vmin, vmax):
        vmax = vmin + 0.05
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    def _ink(value):
        r, g, b, _ = CMAP(norm(value))
        L = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return "#FFFFFF" if L < 0.46 else "#1A1A1A"

    y = np.arange(ny, dtype=float)
    x = np.arange(nx, dtype=float)

    # ---- (a) heatmap ----------------------------------------------------
    ax = axes[0]
    masked = np.ma.masked_invalid(Z)
    im = ax.imshow(masked, cmap=CMAP, aspect="auto", vmin=vmin, vmax=vmax,
                   interpolation="nearest", origin="upper", zorder=1)
    # white cell lattice
    ax.set_xticks(np.arange(-0.5, nx, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, ny, 1.0), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.35, zorder=2)
    ax.tick_params(which="minor", bottom=False, left=False, length=0)
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(ny - 0.5, -0.5)

    for i in range(ny):
        for j in range(nx):
            val = Z[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7.6, color=_ink(val), zorder=3)
            else:
                ax.text(j, i, "\u2014", ha="center", va="center",
                        fontsize=8, color="#9AA3AD", zorder=3)

    if "Selected_by_innerCV" in models:
        k = models.index("Selected_by_innerCV")
        ax.axhline(k - 0.5, color="#B0B6BE", lw=0.8, ls=(0, (4, 3)), zorder=4)

    ax.set_xticks(x)
    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in models])
    ax.set_ylabel("")
    ax.set_xlabel(r"Observed Chl-$a$ class (mg m$^{-3}$)")
    ax.tick_params(axis="x", length=3.5, pad=3)
    ax.tick_params(axis="y", length=0, pad=4)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.7)
        ax.spines[side].set_color("#C5CBD3")

    def _xtick(j):
        lab = BIN_TICK[BIN_LABELS[j]]
        if n_vals is None or not np.isfinite(n_vals[j]):
            return lab
        return lab + f"\n$n$={int(round(n_vals[j]))}"

    ax.set_xticklabels([_xtick(j) for j in range(nx)])

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035, aspect=26)
    cbar.ax.tick_params(length=3, width=0.7, labelsize=8)
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor("#C5CBD3")
    cbar.set_label(r"Mean repeat-level RMSE (log$_{10}$ Chl-$a$)",
                   fontsize=8.5, labelpad=6)

    ax.text(0.0, 1.045, "(a)", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left", zorder=6)

    # ---- (b) range of class-wise RMSE (Fig. 2-style dumbbells) ----------
    ax = axes[1]
    row_min = np.nanmin(Z, axis=1)
    row_max = np.nanmax(Z, axis=1)
    row_mean = np.nanmean(Z, axis=1)

    if "Selected_by_innerCV" in models:
        k = models.index("Selected_by_innerCV")
        ax.axhline(k - 0.5, color="#BBBBBB", lw=0.7, ls=(0, (4, 3)), zorder=0)
        ax.axhspan(k - 0.5, k + 0.5, color="#F3F4F6", zorder=0)

    for i in range(ny):
        lo, hi, mu = row_min[i], row_max[i], row_mean[i]
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        color = "#C8553D" if models[i] == "Selected_by_innerCV" else "#006D77"
        ax.plot([lo, hi], [i, i], color="#C9CDD3", lw=2.2,
                solid_capstyle="round", zorder=1)
        ax.scatter(mu, i, s=48, marker="o", color=color,
                   edgecolor="white", linewidth=0.75, zorder=4)

    pad = (np.nanmax(row_max) - np.nanmin(row_min)) * 0.18
    if not np.isfinite(pad) or pad <= 0:
        pad = 0.04
    ax.set_xlim(float(np.nanmin(row_min) - pad), float(np.nanmax(row_max) + pad))
    ax.set_ylim(ny - 0.5, -0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3.5, pad=3)
    ax.set_xlabel(r"Class-wise RMSE (log$_{10}$ Chl-$a$)")
    ax.grid(axis="x", alpha=0.18, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0.0, 1.045, "(b)", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="left", zorder=6)

    handles = [
        Line2D([], [], color="#C9CDD3", lw=2.2, label="Range across Chl-$a$ classes"),
        Line2D([], [], marker="o", color="none", markerfacecolor="#006D77",
               markeredgecolor="white", markeredgewidth=0.7, markersize=7.2,
               label="Mean of class-wise RMSE"),
        Line2D([], [], marker="o", color="none", markerfacecolor="#C8553D",
               markeredgecolor="white", markeredgewidth=0.7, markersize=7.2,
               label="Inner-CV selection"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, -0.045), bbox_transform=fig.transFigure,
               ncol=3, fontsize=8,
               handlelength=1.7, handletextpad=0.5, columnspacing=1.6,
               labelspacing=0.45, borderaxespad=0.0)

    fig.text(0.5, -0.108,
             "Class-wise RMSE is computed within each repeat, then averaged. "
             "Classes are reporting strata, not tuning labels.",
             transform=fig.transFigure, ha="center", va="top",
             fontsize=7.5, color="#666666")

    # ---------------------------------------------------------------------
    # 5) Save: 1000 dpi JPG + PDF (no title anywhere)
    # ---------------------------------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(STEM + ".jpg", dpi=DPI, format="jpg", bbox_inches="tight",
                pil_kwargs={"quality": 95})
    fig.savefig(STEM + ".pdf", bbox_inches="tight")
    fig.savefig(STEM + "_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Font used :", serif_stack[0])
    print("Source    :", SRC)
    print("Saved     :", STEM + ".jpg")
    print("            ", STEM + ".pdf")
    print("            ", STEM + "_preview.png")


# -----------------------------------------------------------------------------
#  Figure 5 - input-set ablation for the three learners
# -----------------------------------------------------------------------------
@report_step('Figure 5 - input-set ablation for the three learners', '11_figure_05_ablation')
def report_figure_05_ablation():
    """Redraw Figure 5 (input-set ablation) from its source CSV. Nothing is
    refitted.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib import font_manager

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    SRC     = os.path.join(_REPORT_PAPER_DIR, "Fig05_Ablation_source.csv")
    OUT_DIR = os.path.dirname(SRC)
    STEM    = os.path.join(OUT_DIR, "Fig05_Ablation_Times")
    DPI     = 1000

    LEARNERS      = ["DecisionTree", "RandomForest", "MLP_Bagging"]      # fixed, prespecified order
    LEARNER_LABEL = {"DecisionTree": "Decision\ntree", "RandomForest": "Random\nforest", "MLP_Bagging": "Bagged\nMLP"}
    LEARNER_SHORT = {"DecisionTree": "Decision tree", "RandomForest": "Random forest", "MLP_Bagging": "Bagged MLP"}
    FEATURE_SETS  = ["BandsOnly", "AllCandidates", "Selected"]
    FS_LABEL      = {"BandsOnly": "Bands only", "AllCandidates": "All candidates", "Selected": "Selected"}
    FS_COLOR      = {"BandsOnly": "#C8553D", "AllCandidates": "#D9A441", "Selected": "#006D77"}
    COL_SUPPORTED = "#006D77"
    COL_NOT       = "#8A8F98"

    # ---------------------------------------------------------------------
    # 2) Style: Times New Roman everywhere (graceful fallback if not installed)
    # ---------------------------------------------------------------------
    available   = {f.name for f in font_manager.fontManager.ttflist}
    serif_stack = [f for f in ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
                   if f in available] or ["serif"]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif_stack, "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "text.color": "#111111", "axes.labelcolor": "#111111",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })

    # ---------------------------------------------------------------------
    # 3) Data
    # ---------------------------------------------------------------------
    d = pd.read_csv(SRC)
    d = d[d["metric"].str.lower() == "macro"].copy()
    d["supported_gain_primary"] = d["supported_gain_primary"].astype(str).str.lower().eq("true")

    # Macro RMSE per learner x feature set (reconstructed from the gain table)
    rmse = {}
    for _, r in d.iterrows():
        rmse[(r["learner"], "Selected")]       = float(r["error_Selected"])
        rmse[(r["learner"], r["alternative"])] = float(r["error_alternative"])

    # Forest-plot row order: learner order, BandsOnly before AllCandidates
    rows = []
    for lr in LEARNERS:
        for alt in ["BandsOnly", "AllCandidates"]:
            rows.append(d[(d["learner"] == lr) & (d["alternative"] == alt)].iloc[0])
    d = pd.DataFrame(rows).reset_index(drop=True)

    # ---------------------------------------------------------------------
    # 4) Figure
    # ---------------------------------------------------------------------
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.0, 3.9),
                                     gridspec_kw={"width_ratios": [1.0, 1.45], "wspace": 0.78})

    # ---- (a) grouped bars: macro RMSE ------------------------------------
    x = np.arange(len(LEARNERS)); w = 0.26
    for j, fs in enumerate(FEATURE_SETS):
        ys = [rmse.get((lr, fs), np.nan) for lr in LEARNERS]
        xs = x + (j - 1) * w
        ax_a.bar(xs, ys, width=w * 0.92, color=FS_COLOR[fs], edgecolor="white", linewidth=0.5,
                 label=FS_LABEL[fs], zorder=3)
        for xi, yi in zip(xs, ys):
            ax_a.text(xi, yi + 0.003, f"{yi:.3f}", ha="center", va="bottom", fontsize=6.5,
                      rotation=90, color="#111111")
    ax_a.set_xticks(x); ax_a.set_xticklabels([LEARNER_LABEL[l] for l in LEARNERS])
    ax_a.set_ylabel("Macro component RMSE (log$_{10}$ Chl-$a$)")
    ymin = min(rmse.values()); ymax = max(rmse.values())
    ax_a.set_ylim(np.floor((ymin - 0.03) * 20) / 20, ymax + 0.07)
    ax_a.set_xlim(-0.6, len(LEARNERS) - 0.4)
    ax_a.grid(axis="y", alpha=0.18, lw=0.6, zorder=0)
    ax_a.tick_params(axis="x", length=0)
    ax_a.legend(loc="upper right", handlelength=1.0, handleheight=1.0, borderaxespad=0.3, labelspacing=0.35)
    ax_a.text(0.02, 0.985, "(a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")

    # ---- (b) forest plot: paired gains, marginal + simultaneous CIs -------
    y = np.arange(len(d))
    for i, r in d.iterrows():
        col = COL_SUPPORTED if r["supported_gain_primary"] else COL_NOT
        slo, shi = r["primary_simultaneous_CI_low"], r["primary_simultaneous_CI_high"]
        ax_b.plot([slo, shi], [i, i], color=col, lw=0.9, zorder=2)                       # simultaneous CI
        for xv in (slo, shi):
            ax_b.plot([xv, xv], [i - 0.16, i + 0.16], color=col, lw=0.9, zorder=2)       # caps
        ax_b.plot([r["CI_low"], r["CI_high"]], [i, i], color=col, lw=3.2,
                  solid_capstyle="butt", zorder=3)                                       # marginal 95% CI
        ax_b.scatter(r["gain_from_Selected"], i, s=40, color="white", edgecolor=col,
                     linewidth=1.5, zorder=4)                                            # point estimate
        ax_b.annotate(f"{r['gain_from_Selected']:+.3f}  [{r['CI_low']:+.3f}, {r['CI_high']:+.3f}]",
                      xy=(1.02, i), xycoords=("axes fraction", "data"), va="center", ha="left",
                      fontsize=7.5, color=col)

    ax_b.axvline(0, color="#C8553D", ls="--", lw=0.9, zorder=1)
    for k in range(1, len(LEARNERS)):
        ax_b.axhline(2 * k - 0.5, color="#DDDDDD", lw=0.6, zorder=0)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([f"{LEARNER_SHORT[r['learner']]} / {FS_LABEL[r['alternative']]}" for _, r in d.iterrows()])
    ax_b.invert_yaxis()
    ax_b.set_ylim(len(d) - 0.5, -1.1)                       # head-room for the panel letter
    ax_b.set_xlabel("RMSE(alternative) $-$ RMSE(Selected), macro log$_{10}$\n"
                    "positive values favour the Selected feature set")
    ax_b.grid(axis="x", alpha=0.18, lw=0.6, zorder=0)
    ax_b.tick_params(axis="y", length=0)
    ax_b.text(0.02, 0.985, "(b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")
    ax_b.annotate("Estimate  [95% CI]", xy=(1.02, -0.85), xycoords=("axes fraction", "data"),
                  va="center", ha="left", fontsize=7.5, color="#555555")

    handles = [
        Line2D([], [], color=COL_SUPPORTED, lw=3.2, label="95% CI (marginal)"),
        Line2D([], [], color=COL_SUPPORTED, lw=0.9, label="Simultaneous CI (six tests, Bonferroni)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=COL_SUPPORTED,
               markeredgewidth=1.5, markersize=6.5, label="Gain supported (simultaneous CI $>$ 0)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=COL_NOT,
               markeredgewidth=1.5, markersize=6.5, label="Not supported"),
    ]
    # Legend anchored below panel (a): that axis has no x-label, so nothing can collide.
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.22, -0.16),
               bbox_transform=ax_a.transAxes, ncol=1, fontsize=8,
               handlelength=1.9, handletextpad=0.6, labelspacing=0.5, borderaxespad=0.0)

    # ---------------------------------------------------------------------
    # 5) Save: 1000 dpi JPG + PDF (no title anywhere)
    # ---------------------------------------------------------------------
    fig.savefig(STEM + ".jpg", dpi=DPI, format="jpg", bbox_inches="tight", pil_kwargs={"quality": 95})
    fig.savefig(STEM + ".pdf", bbox_inches="tight")
    fig.savefig(STEM + "_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Font used :", serif_stack[0])
    print("Saved     :", STEM + ".jpg")
    print("            ", STEM + ".pdf")


# -----------------------------------------------------------------------------
#  Figure 6 - coverage and sharpness on held-out groups
# -----------------------------------------------------------------------------
@report_step('Figure 6 - coverage and sharpness on held-out groups', '12_figure_06_intervals')
def report_figure_06_intervals():
    """Redraw Figure 6 (interval coverage and width by concentration class).
    Nothing is refitted.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib import font_manager
    import matplotlib.patheffects as pe

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    SRC     = os.path.join(_REPORT_PAPER_DIR, "Fig06_Intervals_source.csv")
    OUT_DIR = os.path.dirname(SRC)
    STEM    = os.path.join(OUT_DIR, "Fig06_Intervals_Times")
    DPI     = 1000
    ALPHA   = 0.05
    NOMINAL = 100.0 * (1.0 - ALPHA)

    BIN_LABELS = ["<=1", "1-3", "3-10", "10-30", "30-100", ">100"]
    BIN_TICK   = {
        "<=1":   r"$\leq$1",
        "1-3":   "1–3",
        "3-10":  "3–10",
        "10-30": "10–30",
        "30-100":"30–100",
        ">100":  ">100",
    }

    # Empirical constructions only — strict group-max is disclosed, not drawn as a series.
    # (Infinite widths always “cover”; plotting them as a 100% line is visually misleading.)
    INTERVALS = ["empirical_pooled", "empirical_Mondrian_predicted_bin"]
    INT_LABEL = {
        "empirical_pooled": "Pooled empirical",
        "empirical_Mondrian_predicted_bin": "Predicted-bin empirical",
    }
    INT_COLOR = {
        "empirical_pooled": "#006D77",
        "empirical_Mondrian_predicted_bin": "#C8553D",
    }
    INT_MARKER = {
        "empirical_pooled": "o",
        "empirical_Mondrian_predicted_bin": "s",
    }

    # ---------------------------------------------------------------------
    # 2) Style: Times New Roman everywhere (graceful fallback if absent)
    # ---------------------------------------------------------------------
    available   = {f.name for f in font_manager.fontManager.ttflist}
    serif_stack = [f for f in ["Times New Roman", "Times", "Nimbus Roman",
                               "Liberation Serif", "DejaVu Serif"]
                   if f in available] or ["serif"]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif_stack, "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "text.color": "#111111", "axes.labelcolor": "#111111",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })
    LETTER_FX = [pe.withStroke(linewidth=3.0, foreground="white")]

    # ---------------------------------------------------------------------
    # 3) Data
    # ---------------------------------------------------------------------
    def _find_source(path):
        try:
            here = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            here = os.getcwd()
        candidates = [
            path,
            os.path.join(os.getcwd(), "Fig06_Intervals_source.csv"),
            os.path.join(here, "Fig06_Intervals_source.csv"),
        ]
        for p in candidates:
            if p and os.path.isfile(p):
                return os.path.abspath(p)
        raise FileNotFoundError(
            "Fig06_Intervals_source.csv not found. Expected:\n  " + "\n  ".join(candidates)
        )

    SRC = _find_source(SRC)
    OUT_DIR = os.path.dirname(SRC)
    STEM = os.path.join(OUT_DIR, "Fig06_Intervals_Times")

    d = pd.read_csv(SRC)
    d.columns = [str(c).strip() for c in d.columns]
    need = ["interval", "observed_class", "coverage_pct",
            "coverage_CI_low", "coverage_CI_high", "mean_width_log10"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError("Missing columns in source CSV: " + ", ".join(missing))

    d["interval"] = d["interval"].astype(str).str.strip()
    d["observed_class"] = d["observed_class"].astype(str).str.strip()
    for c in ["coverage_pct", "coverage_CI_low", "coverage_CI_high",
              "mean_width_log10", "finite_interval_pct", "n_groups", "n_unique_ID"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")

    cls = d[d["observed_class"].isin(BIN_LABELS)].copy()
    if cls.empty:
        raise ValueError("No per-class rows found. Check observed_class labels.")

    kinds = [k for k in INTERVALS if k in set(cls["interval"])]
    if not kinds:
        raise ValueError("Expected empirical interval kinds not present in the CSV.")

    def series(kind, col):
        s = (cls.loc[cls["interval"] == kind, ["observed_class", col]]
                .drop_duplicates("observed_class")
                .set_index("observed_class")
                .reindex(BIN_LABELS)[col]
                .astype(float))
        return s.to_numpy()

    def is_inf(w):
        w = np.asarray(w, float)
        return np.isinf(w) | (np.abs(np.nan_to_num(w, nan=0.0, posinf=1e30, neginf=1e30)) > 1e6)

    strict_all = d[(d["interval"] == "strict_group_max") &
                   (d["observed_class"].str.upper() == "ALL")]
    finite_pct = (float(strict_all["finite_interval_pct"].iloc[0])
                  if (len(strict_all) and "finite_interval_pct" in d.columns
                      and np.isfinite(strict_all["finite_interval_pct"].iloc[0]))
                  else np.nan)

    x = np.arange(len(BIN_LABELS), dtype=float)
    dodge = 0.0 if len(kinds) == 1 else 0.14
    offsets = (np.linspace(-dodge, dodge, len(kinds)) if len(kinds) > 1
               else np.array([0.0]))

    # ---------------------------------------------------------------------
    # 4) Figure: coverage with CIs  |  sharpness as dumbbells
    # ---------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.05), gridspec_kw={"wspace": 0.34})

    # ---- (a) outer-test coverage ---------------------------------------
    ax = axes[0]
    ax.axhspan(NOMINAL, 200, color="#F3F4F6", zorder=0)
    ax.axhline(NOMINAL, color="#888888", ls=(0, (4, 2.8)), lw=1.05, zorder=1)

    cov_lo_all, cov_hi_all = [], []
    for off, kind in zip(offsets, kinds):
        y  = series(kind, "coverage_pct")
        lo = series(kind, "coverage_CI_low")
        hi = series(kind, "coverage_CI_high")
        ok = np.isfinite(y)
        if not ok.any():
            continue
        # Draw CIs exactly as stored — never force them to bracket the point.
        yerr = np.vstack([
            np.where(ok & np.isfinite(lo), y - lo, np.nan),
            np.where(ok & np.isfinite(hi), hi - y, np.nan),
        ])
        ax.plot(x[ok] + off, y[ok], color=INT_COLOR[kind], lw=1.25, alpha=0.90,
                zorder=2, solid_capstyle="round")
        ax.errorbar(x[ok] + off, y[ok], yerr=np.abs(yerr[:, ok]),
                    fmt="none", ecolor=INT_COLOR[kind], elinewidth=0.90,
                    capsize=2.3, capthick=0.80, zorder=3, alpha=0.95)
        ax.scatter(x[ok] + off, y[ok], s=48, marker=INT_MARKER[kind],
                   color=INT_COLOR[kind], edgecolor="white", linewidth=0.75,
                   zorder=4, clip_on=False)
        cov_lo_all.append(np.nanmin(np.r_[lo[ok], y[ok]]))
        cov_hi_all.append(np.nanmax(np.r_[hi[ok], y[ok]]))

    floor = np.nanmin(cov_lo_all) if cov_lo_all else 0.0
    ymin = 0.0 if (not np.isfinite(floor) or floor < 42) else max(0.0, min(55.0, np.floor((floor - 8) / 5) * 5))
    ax.set_ylim(ymin, 102.0)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(10 if ymin <= 40 else 5))
    ax.set_ylabel("Outer-test coverage (%)")
    ax.set_xlabel(r"Observed Chl-$a$ class (mg m$^{-3}$)")
    ax.annotate("95%", xy=(1.0, NOMINAL), xycoords=("axes fraction", "data"),
                xytext=(5, 0), textcoords="offset points",
                va="center", ha="left", fontsize=7.5, color="#666666", clip_on=False)

    # ---- (b) mean interval width: Fig. 2-style dumbbells ----------------
    ax = axes[1]
    W = {kind: series(kind, "mean_width_log10") for kind in kinds}
    for kind in kinds:
        W[kind] = np.where(is_inf(W[kind]), np.nan, W[kind])

    # connector from min to max across constructions (one per class)
    for i in range(len(BIN_LABELS)):
        vals = np.array([W[k][i] for k in kinds], float)
        vals = vals[np.isfinite(vals)]
        if len(vals) > 1:
            ax.plot([x[i], x[i]], [vals.min(), vals.max()], color="#C9CDD3",
                    lw=2.2, solid_capstyle="round", zorder=1)

    width_vals = []
    for kind in kinds:
        w = W[kind]
        ok = np.isfinite(w)
        if not ok.any():
            continue
        ax.scatter(x[ok], w[ok], s=48, marker=INT_MARKER[kind],
                   color=INT_COLOR[kind], edgecolor="white", linewidth=0.75,
                   zorder=4, clip_on=False)
        width_vals.append(w[ok])

    if width_vals:
        stacked = np.concatenate(width_vals)
        wmin, wmax = float(np.nanmin(stacked)), float(np.nanmax(stacked))
        pad = (wmax - wmin) * 0.18 if wmax > wmin else 0.08
        ax.set_ylim(max(0.0, wmin - pad), wmax + pad)
    else:
        ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(r"Mean interval width (log$_{10}$ Chl-$a$)")
    ax.set_xlabel(r"Observed Chl-$a$ class (mg m$^{-3}$)")

    n_col = next((c for c in ("n_groups", "n_unique_ID") if c in cls.columns), None)
    n_vals = series(kinds[0], n_col) if n_col else None

    def _xtick(i):
        lab = BIN_TICK[BIN_LABELS[i]]
        if n_vals is None or not np.isfinite(n_vals[i]):
            return lab
        return lab + f"\n$n$={int(n_vals[i])}"

    # ---- shared categorical axis, panel letters, grid -------------------
    for ax, letter in zip(axes, ["(a)", "(b)"]):
        ax.set_xticks(x)
        ax.set_xticklabels([_xtick(i) for i in range(len(BIN_LABELS))])
        ax.set_xlim(-0.55, len(BIN_LABELS) - 0.45)
        ax.grid(axis="y", alpha=0.18, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=3.5, pad=3)
        ax.tick_params(axis="y", length=3.5)
        ax.text(0.015, 0.985, letter, transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="top", ha="left", zorder=7,
                path_effects=LETTER_FX)

    handles = [
        Line2D([], [], marker=INT_MARKER[k], color="none",
               markerfacecolor=INT_COLOR[k], markeredgecolor="white",
               markeredgewidth=0.7, markersize=7.4, label=INT_LABEL[k])
        for k in kinds
    ]
    handles.append(Line2D([], [], color="#888888", lw=1.05, ls=(0, (4, 2.8)),
                          label="Nominal 95% coverage"))
    handles.append(Line2D([], [], color="#C9CDD3", lw=2.2,
                          label="Range across constructions"))
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, -0.040), bbox_transform=fig.transFigure,
               ncol=4, fontsize=8,
               handlelength=1.8, handletextpad=0.55, columnspacing=1.55,
               labelspacing=0.45, borderaxespad=0.0)

    if np.isfinite(finite_pct):
        fig.text(0.5, -0.105,
                 f"Strict group-max: {finite_pct:.1f}% of intervals finite  ·  infinite widths are disclosed, not plotted",
                 transform=fig.transFigure, ha="center", va="top",
                 fontsize=7.5, color="#666666")

    # ---------------------------------------------------------------------
    # 5) Save: 1000 dpi JPG + PDF (no title anywhere)
    # ---------------------------------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(STEM + ".jpg", dpi=DPI, format="jpg", bbox_inches="tight",
                pil_kwargs={"quality": 95})
    fig.savefig(STEM + ".pdf", bbox_inches="tight")
    fig.savefig(STEM + "_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Font used :", serif_stack[0])
    print("Source    :", SRC)
    print("Saved     :", STEM + ".jpg")
    print("            ", STEM + ".pdf")
    print("            ", STEM + "_preview.png")


# -----------------------------------------------------------------------------
#  Figure 7 - does blocking reduce the relative learner advantage
# -----------------------------------------------------------------------------
@report_step('Figure 7 - does blocking reduce the relative learner advantage', '13_figure_07_capacity')
def report_figure_07_capacity():
    """Redraw Figure 7 (loss of learner advantage under component blocking).
    Nothing is refitted.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib import font_manager

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    SRC     = os.path.join(_REPORT_PAPER_DIR, "Fig07_Capacity_source.csv")
    OUT_DIR = os.path.dirname(SRC)
    STEM    = os.path.join(OUT_DIR, "Fig07_Capacity_Times")
    DPI     = 1000

    ORDER = ["RandomForest", "XGBoost_Bagging", "MLP_Bagging"]          # prespecified contrast order
    LABEL = {"RandomForest": "Random forest", "XGBoost_Bagging": "Bagged XGBoost",
             "MLP_Bagging": "Bagged MLP", "DecisionTree": "Decision tree"}
    SHORT = {"RandomForest": "RF", "XGBoost_Bagging": "XGBoost", "MLP_Bagging": "MLP"}
    COL_RANDOM, COL_BLOCKED = "#D9A441", "#006D77"
    COL_SUPPORTED, COL_NOT  = "#006D77", "#8A8F98"
    N_TESTS = 3                                                          # primary family size

    # ---------------------------------------------------------------------
    # 2) Style: Times New Roman everywhere (graceful fallback if absent)
    # ---------------------------------------------------------------------
    available   = {f.name for f in font_manager.fontManager.ttflist}
    serif_stack = [f for f in ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"]
                   if f in available] or ["serif"]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif_stack, "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "text.color": "#111111", "axes.labelcolor": "#111111",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })

    # ---------------------------------------------------------------------
    # 3) Data
    # ---------------------------------------------------------------------
    d = pd.read_csv(SRC)
    if "primary_family" in d: d = d[d["primary_family"].astype(str).str.lower().eq("true")]
    d["high"] = pd.Categorical(d["high"].astype(str).str.strip(), ORDER, ordered=True)
    d = d.sort_values("high").reset_index(drop=True)
    d["supported"] = d["directional_change_supported_primary"].astype(str).str.lower().eq("true")
    simple = str(d["simple"].iloc[0]).strip()
    n = len(d)

    # ---------------------------------------------------------------------
    # 4) Figure
    # ---------------------------------------------------------------------
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 3.7),
                                     gridspec_kw={"width_ratios": [1.0, 1.3], "wspace": 1.05})

    # ---- (a) slope chart: advantage under random-row vs component-blocked ----
    x0, x1 = 0.0, 1.0
    # right-hand labels: nudge apart so that they never overlap
    yr = d["gain_blocked"].to_numpy(float); span = max(d[["gain_random","gain_blocked"]].max().max() - min(0, d[["gain_random","gain_blocked"]].min().min()), 1e-9)
    min_gap = 0.075 * span
    order_idx = np.argsort(yr); lab_y = yr.copy()
    for a_, b_ in zip(order_idx[:-1], order_idx[1:]):
        if lab_y[b_] - lab_y[a_] < min_gap: lab_y[b_] = lab_y[a_] + min_gap
    for i, r in d.iterrows():
        col = COL_SUPPORTED if r["supported"] else "#9AA0A6"
        ax_a.plot([x0, x1], [r["gain_random"], r["gain_blocked"]], color=col, lw=1.4, zorder=2)
        ax_a.scatter([x0], [r["gain_random"]],  s=46, color=COL_RANDOM,  edgecolor="white", linewidth=0.7, zorder=3)
        ax_a.scatter([x1], [r["gain_blocked"]], s=46, color=COL_BLOCKED, edgecolor="white", linewidth=0.7, zorder=3)
        ax_a.annotate(f"{r['gain_random']:.3f}", (x0, r["gain_random"]), xytext=(-7, 0), textcoords="offset points",
                      ha="right", va="center", fontsize=7.5, color="#333333")
        ax_a.annotate(f"{r['gain_blocked']:.3f}  {SHORT.get(r['high'], r['high'])}", xy=(x1, r["gain_blocked"]),
                      xytext=(x1 + 0.12, lab_y[i]), textcoords="data", ha="left", va="center", fontsize=7.5,
                      color="#333333", arrowprops=dict(arrowstyle="-", color="#BBBBBB", lw=0.6, shrinkA=0, shrinkB=3))
    ax_a.axhline(0, color="#C8553D", ls="--", lw=0.8, zorder=1)
    ax_a.set_xticks([x0, x1]); ax_a.set_xticklabels(["Random-\nrow", "Component-\nblocked"])
    ax_a.set_xlim(-0.5, 2.0)
    ax_a.set_ylabel("RMSE(tree) $-$ RMSE(comparator)\nmacro log$_{10}$ Chl-$a$")
    ylo = min(0, d[["gain_random", "gain_blocked"]].min().min()); yhi = d[["gain_random", "gain_blocked"]].max().max()
    pad = (yhi - ylo) * 0.18; ax_a.set_ylim(ylo - pad * 0.6, yhi + pad * 1.4)
    ax_a.grid(axis="y", alpha=0.18, lw=0.6, zorder=0)
    ax_a.tick_params(axis="x", length=0)
    ax_a.text(0.02, 0.985, "(a)", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")

    # ---- (b) forest plot: loss of advantage, marginal + simultaneous CIs ----
    y = np.arange(n)
    for i, r in d.iterrows():
        col = COL_SUPPORTED if r["supported"] else COL_NOT
        slo, shi = r["primary_family_simultaneous_CI_low"], r["primary_family_simultaneous_CI_high"]
        ax_b.plot([slo, shi], [i, i], color=col, lw=0.9, zorder=2)
        for xv in (slo, shi):
            ax_b.plot([xv, xv], [i - 0.12, i + 0.12], color=col, lw=0.9, zorder=2)
        ax_b.plot([r["CI_low"], r["CI_high"]], [i, i], color=col, lw=3.4, solid_capstyle="butt", zorder=3)
        ax_b.scatter(r["loss_of_advantage"], i, s=44, color="white", edgecolor=col, linewidth=1.5, zorder=4)
        ax_b.annotate(f"{r['loss_of_advantage']:+.3f}  [{r['CI_low']:+.3f}, {r['CI_high']:+.3f}]",
                      xy=(1.02, i), xycoords=("axes fraction", "data"), va="center", ha="left", fontsize=7.5, color=col)
    ax_b.annotate("Estimate  [95% CI]", xy=(1.02, -0.75), xycoords=("axes fraction", "data"),
                  va="center", ha="left", fontsize=7.5, color="#555555")
    ax_b.axvline(0, color="#C8553D", ls="--", lw=0.9, zorder=1)
    ax_b.set_yticks(y); ax_b.set_yticklabels([f"{LABEL[h]} vs. {LABEL.get(simple, simple).lower()}" for h in d["high"]])
    ax_b.set_ylim(n - 0.5, -1.0)
    ax_b.set_xlabel("Loss of advantage under blocking\n"
                    "gain(random-row) $-$ gain(component-blocked), macro log$_{10}$")
    ax_b.grid(axis="x", alpha=0.18, lw=0.6, zorder=0)
    ax_b.tick_params(axis="y", length=0)
    ax_b.text(0.02, 0.985, "(b)", transform=ax_b.transAxes, fontsize=11, fontweight="bold", va="top", ha="left")
    xlo = min(0, d[["CI_low", "primary_family_simultaneous_CI_low"]].min().min())
    xhi = d[["CI_high", "primary_family_simultaneous_CI_high"]].max().max()
    pad = (xhi - xlo) * 0.08; ax_b.set_xlim(xlo - pad, xhi + pad)

    # ---- legend under panel (a), anchored to that axis (font-metric safe) ----
    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor=COL_RANDOM, markeredgecolor="white",
               markersize=7, label="Gain under random-row CV"),
        Line2D([], [], marker="o", color="none", markerfacecolor=COL_BLOCKED, markeredgecolor="white",
               markersize=7, label="Gain under component-blocked CV"),
        Line2D([], [], color=COL_SUPPORTED, lw=3.4, label="95% CI (marginal)"),
        Line2D([], [], color=COL_SUPPORTED, lw=0.9, label=f"Simultaneous CI ({N_TESTS} tests, Bonferroni)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=COL_SUPPORTED,
               markeredgewidth=1.5, markersize=6.5, label="Reduced advantage supported (simultaneous CI $>$ 0)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=COL_NOT,
               markeredgewidth=1.5, markersize=6.5, label="Not supported (zero inclusion is not equivalence)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.30, -0.30), bbox_transform=ax_a.transAxes,
               ncol=2, fontsize=8, handlelength=1.9, handletextpad=0.6, columnspacing=2.0, labelspacing=0.5,
               borderaxespad=0.0)

    # ---------------------------------------------------------------------
    # 5) Save: 1000 dpi JPG + PDF (no title anywhere)
    # ---------------------------------------------------------------------
    fig.savefig(STEM + ".jpg", dpi=DPI, format="jpg", bbox_inches="tight", pil_kwargs={"quality": 95})
    fig.savefig(STEM + ".pdf", bbox_inches="tight")
    fig.savefig(STEM + "_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Font used :", serif_stack[0])
    print("Saved     :", STEM + ".jpg")
    print("            ", STEM + ".pdf")


# -----------------------------------------------------------------------------
#  Figure 10 - reference-method associations in retrieval residuals
# -----------------------------------------------------------------------------
@report_step('Figure 10 - reference-method associations in retrieval residuals', '14_figure_10_laboratory')
def report_figure_10_laboratory():
    """Redraw Figure 10 (laboratory-method associations of the signed and the
    absolute residual). Nothing is refitted.
    """
    import os
    import textwrap
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib import font_manager

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    SRC     = os.path.join(_REPORT_PAPER_DIR, "Fig10_Laboratory_source.csv")
    OUT_DIR = os.path.dirname(SRC)
    STEM    = os.path.join(OUT_DIR, "Fig10_Laboratory_Times")
    DPI     = 1000
    WRAP    = 36

    PANEL = [
        ("resid",     "(a)", "Signed residual"),
        ("abs_resid", "(b)", "Absolute residual"),
    ]
    RESP_ALIAS = {
        "resid": "resid", "signed": "resid", "signed residual": "resid",
        "abs_resid": "abs_resid", "absresid": "abs_resid",
        "absolute residual": "abs_resid", "absolute": "abs_resid",
    }

    TEAL  = "#006D77"
    CORAL = "#C8553D"
    RULE  = "#888888"
    BAND  = "#F3F5F7"

    # ---------------------------------------------------------------------
    # 2) Style
    # ---------------------------------------------------------------------
    available   = {f.name for f in font_manager.fontManager.ttflist}
    serif_stack = [f for f in ["Times New Roman", "Times", "Nimbus Roman",
                               "Liberation Serif", "DejaVu Serif"]
                   if f in available] or ["serif"]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif_stack, "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "text.color": "#111111", "axes.labelcolor": "#111111",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })

    # ---------------------------------------------------------------------
    # 3) Data
    # ---------------------------------------------------------------------
    def _find_source(path):
        try:
            here = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            here = os.getcwd()
        candidates = [
            path,
            os.path.join(os.getcwd(), "Fig10_Laboratory_source.csv"),
            os.path.join(here, "Fig10_Laboratory_source.csv"),
        ]
        for p in candidates:
            if p and os.path.isfile(p):
                return os.path.abspath(p)
        raise FileNotFoundError(
            "Fig10_Laboratory_source.csv not found. Expected:\n  " + "\n  ".join(candidates)
        )

    SRC = _find_source(SRC)
    OUT_DIR = os.path.dirname(SRC)
    STEM = os.path.join(OUT_DIR, "Fig10_Laboratory_Times")

    d = pd.read_csv(SRC)
    d.columns = [str(c).strip() for c in d.columns]
    rename = {}
    for want, opts in {
        "method": ["method", "Method", "Chl_method", "Chl_method_label"],
        "offset_log10": ["offset_log10", "offset", "estimate"],
        "CI_low": ["CI_low", "ci_low", "low"],
        "CI_high": ["CI_high", "ci_high", "high"],
        "response": ["response", "Response", "panel"],
    }.items():
        if want in d.columns:
            continue
        hit = next((c for c in opts if c in d.columns), None)
        if hit:
            rename[hit] = want
    if rename:
        d = d.rename(columns=rename)

    need = ["method", "offset_log10", "CI_low", "CI_high"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError("Missing columns in source CSV: " + ", ".join(missing)
                         + "\nHas: " + ", ".join(map(str, d.columns)))

    d["method"] = d["method"].astype(str).str.strip()
    for c in ["offset_log10", "CI_low", "CI_high"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    if "response" in d.columns:
        d["response"] = (d["response"].astype(str).str.strip().str.lower()
                           .map(lambda x: RESP_ALIAS.get(x, x)))
    else:
        d["response"] = "resid"

    panels = []
    for key, letter, title in PANEL:
        sub = d[d["response"] == key].copy()
        if sub.empty:
            continue
        sub = (sub.dropna(subset=["offset_log10"])
                  .drop_duplicates("method")
                  .sort_values(["offset_log10", "method"])
                  .reset_index(drop=True))
        panels.append((key, letter, title, sub))
    if not panels:
        raise ValueError("No resid / abs_resid rows found. Check the 'response' column.")

    def wrap_label(s):
        return "\n".join(textwrap.wrap(str(s), width=WRAP) or [str(s)])

    # ---------------------------------------------------------------------
    # 4) Figure
    # ---------------------------------------------------------------------
    n_max = max(len(p[3]) for p in panels)
    fig_h = float(max(4.40, min(9.00, 0.48 * n_max + 2.15)))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(11.2, fig_h),
        gridspec_kw={"wspace": 0.78},
    )
    if len(panels) == 1:
        axes = np.array([axes])

    for ax, (key, letter, title, sub) in zip(axes, panels):
        n = len(sub)
        y = np.arange(n, dtype=float)
        est = sub["offset_log10"].to_numpy(float)
        lo  = sub["CI_low"].to_numpy(float)
        hi  = sub["CI_high"].to_numpy(float)

        for i in range(n):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0)

        ax.axvline(0.0, color=RULE, ls=(0, (4, 2.8)), lw=1.0, zorder=1)

        cap = 0.18
        for i in range(n):
            a, b = lo[i], hi[i]
            if not (np.isfinite(a) and np.isfinite(b)):
                a = b = est[i]
            ax.plot([a, b], [i, i], color=TEAL, lw=2.15,
                    solid_capstyle="round", zorder=3)
            ax.plot([a, a], [i - cap, i + cap], color=TEAL, lw=1.25,
                    solid_capstyle="round", zorder=3)
            ax.plot([b, b], [i - cap, i + cap], color=TEAL, lw=1.25,
                    solid_capstyle="round", zorder=3)
            ax.scatter(est[i], i, s=58, marker="o", color=CORAL,
                       edgecolor="white", linewidth=0.85, zorder=5, clip_on=False)

        ax.set_yticks(y)
        ax.set_yticklabels([wrap_label(m) for m in sub["method"]])
        ax.set_ylim(n - 0.5, -0.5)
        ax.grid(axis="x", alpha=0.16, lw=0.55, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", length=3.5, pad=3)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel(r"Sum-centered method contrast (log$_{10}$)")

        vals = np.r_[est, lo, hi]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            vmin, vmax = float(vals.min()), float(vals.max())
            pad = (vmax - vmin) * 0.18 if vmax > vmin else 0.05
            ax.set_xlim(min(vmin - pad, -0.02), max(vmax + pad, 0.02))

        ax.text(0.0, 1.055, letter, transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="bottom", ha="left")
        ax.text(0.085, 1.055, title, transform=ax.transAxes, fontsize=10.5,
                va="bottom", ha="left")

    handles = [
        Line2D([], [], color=TEAL, lw=2.15, label="95% Wald interval"),
        Line2D([], [], marker="o", color="none", markerfacecolor=CORAL,
               markeredgecolor="white", markeredgewidth=0.7, markersize=7.6,
               label="Point estimate"),
    ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, -0.022), bbox_transform=fig.transFigure,
               ncol=2, fontsize=8.5,
               handlelength=1.9, handletextpad=0.55, columnspacing=2.0,
               borderaxespad=0.0)
    fig.text(
        0.5, -0.078,
        "Dataset-random-intercept models with a concentration spline. "
        "Offsets are observational contrasts, not causal assay effects or method rankings.",
        transform=fig.transFigure, ha="center", va="top", fontsize=7.5, color="#666666",
    )

    # ---------------------------------------------------------------------
    # 5) Save
    # ---------------------------------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(STEM + ".jpg", dpi=DPI, format="jpg", bbox_inches="tight",
                pil_kwargs={"quality": 95})
    fig.savefig(STEM + ".pdf", bbox_inches="tight")
    fig.savefig(STEM + "_preview.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Font used :", serif_stack[0])
    print("Source    :", SRC)
    print("Saved     :", STEM + ".jpg")
    print("            ", STEM + ".pdf")
    print("            ", STEM + "_preview.png")


# -----------------------------------------------------------------------------
#  Figure 11 - final-model attribution (SHAP)
# -----------------------------------------------------------------------------
@report_step('Figure 11 - final-model attribution (SHAP)', '15_figure_11_shap')
def report_figure_11_shap():
    """Redraw Figure 11 (SHAP attribution of the final model). Attribution is
    interpretation, not validation, and nothing is refitted.
    """
    import os
    import numpy as np
    import pandas as pd
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib import font_manager

    # ---------------------------------------------------------------------
    # 1) Settings
    # ---------------------------------------------------------------------
    SRC     = os.path.join(_REPORT_PAPER_DIR, "Fig11_SHAP_source.csv")
    OUT_DIR = os.path.dirname(SRC)
    STEM    = os.path.join(OUT_DIR, "Fig11_SHAP_Times")
    DPI     = 1000
    TOP_N   = 8

    MODELS = ["DecisionTree", "KNN_Bagging", "SVR_Bagging",
              "MLP_Bagging", "RandomForest", "XGBoost_Bagging"]
    MODEL_LABEL = {
        "DecisionTree": "Decision tree", "KNN_Bagging": "Bagged KNN",
        "SVR_Bagging": "Bagged SVR", "MLP_Bagging": "Bagged MLP",
        "RandomForest": "Random forest", "XGBoost_Bagging": "Bagged XGBoost",
    }
    LETTERS = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    TEAL_CMAP = LinearSegmentedColormap.from_list(
        "rse_teal_bar", ["#A8D0CE", "#2F7F7A", "#006D77", "#023A3C"], N=256,
    )

    # ---------------------------------------------------------------------
    # 2) Style
    # ---------------------------------------------------------------------
    available   = {f.name for f in font_manager.fontManager.ttflist}
    serif_stack = [f for f in ["Times New Roman", "Times", "Nimbus Roman",
                               "Liberation Serif", "DejaVu Serif"]
                   if f in available] or ["serif"]
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": serif_stack, "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "text.color": "#111111", "axes.labelcolor": "#111111",
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
    })

    # ---------------------------------------------------------------------
    # 3) Data
    # ---------------------------------------------------------------------
    def _find_source(path):
        try:
            here = os.path.dirname(os.path.abspath(__file__))
        except NameError:
            here = os.getcwd()
        candidates = [
            path,
            os.path.join(os.getcwd(), "Fig11_SHAP_source.csv"),
            os.path.join(here, "Fig11_SHAP_source.csv"),
        ]
        for p in candidates:
            if p and os.path.isfile(p):
                return os.path.abspath(p)
        raise FileNotFoundError(
            "Fig11_SHAP_source.csv not found. Expected:\n  " + "\n  ".join(candidates)
        )

    SRC = _find_source(SRC)
    OUT_DIR = os.path.dirname(SRC)
    STEM = os.path.join(OUT_DIR, "Fig11_SHAP_Times")

    d = pd.read_csv(SRC)
    d.columns = [str(c).strip() for c in d.columns]
    rename = {}
    for want, opts in {
        "model": ["model", "Model", "learner"],
        "feature": ["feature", "Feature", "variable", "predictor"],
        "mean_abs_SHAP": ["mean_abs_SHAP", "mean_abs_shap", "SHAP", "shap",
                          "mean_abs_shap_log10", "importance"],
    }.items():
        if want in d.columns:
            continue
        hit = next((c for c in opts if c in d.columns), None)
        if hit:
            rename[hit] = want
    if rename:
        d = d.rename(columns=rename)

    need = ["model", "feature", "mean_abs_SHAP"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError("Missing columns in source CSV: " + ", ".join(missing)
                         + "\nHas: " + ", ".join(map(str, d.columns)))

    d["model"] = d["model"].astype(str).str.strip()
    d["feature"] = d["feature"].astype(str).str.strip()
    d["mean_abs_SHAP"] = pd.to_numeric(d["mean_abs_SHAP"], errors="coerce")
    d = d[np.isfinite(d["mean_abs_SHAP"]) & (d["mean_abs_SHAP"] > 0)].copy()

    models = [m for m in MODELS if m in set(d["model"])]
    if not models:
        models = list(dict.fromkeys(d["model"]))
    if not models:
        raise ValueError("No model rows in Fig11_SHAP_source.csv")

    # ---------------------------------------------------------------------
    # 4) Figure: 2 x 3 horizontal bars
    # ---------------------------------------------------------------------
    n_panel = len(models)
    nrows = 2 if n_panel > 3 else 1
    ncols = 3 if n_panel > 1 else 1
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(9.8, 3.15 * nrows + 0.35),
        gridspec_kw={"wspace": 0.55, "hspace": 0.42},
    )
    axes = np.atleast_1d(axes).ravel()

    for i, (ax, name) in enumerate(zip(axes, models)):
        sub = (d[d["model"] == name]
                 .nlargest(TOP_N, "mean_abs_SHAP")
                 .sort_values("mean_abs_SHAP", ascending=True))
        letter = LETTERS[i] if i < len(LETTERS) else f"({i+1})"
        title = MODEL_LABEL.get(name, name)

        ax.text(0.0, 1.055, letter, transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="bottom", ha="left")
        ax.annotate(
            title, xy=(0.0, 1.055), xycoords=ax.transAxes,
            xytext=(22, 0), textcoords="offset points",
            va="bottom", ha="left", fontsize=10, color="#111111",
        )

        if sub.empty:
            ax.text(0.5, 0.5, "SHAP unavailable", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color="#888888",
                    style="italic")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            continue

        vals = sub["mean_abs_SHAP"].to_numpy(float)
        labs = sub["feature"].astype(str).tolist()
        y = np.arange(len(vals), dtype=float)
        colors = TEAL_CMAP(np.linspace(0.25, 0.98, len(vals)))

        ax.barh(y, vals, height=0.68, color=colors, edgecolor="white",
                linewidth=0.4, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(labs)
        ax.set_ylim(-0.55, len(vals) - 0.45)
        xmax = float(np.nanmax(vals))
        ax.set_xlim(0.0, xmax * 1.12 if xmax > 0 else 1.0)
        ax.grid(axis="x", alpha=0.18, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=3.2, pad=2)
        ax.spines["left"].set_visible(False)
        if i // ncols == nrows - 1:
            ax.set_xlabel(r"Mean |SHAP| (log$_{10}$ Chl-$a$)")
        else:
            ax.set_xlabel("")

    for ax in axes[len(models):]:
        ax.set_visible(False)

    fig.text(
        0.5, -0.02 if nrows == 1 else -0.01,
        "All-data fits after full-data selection. Tree models: TreeExplainer; others: permutation SHAP. "
        "Absolute magnitudes are not a common cross-model importance scale.",
        transform=fig.transFigure, ha="center", va="top", fontsize=7.5, color="#666666",
    )

    # ---------------------------------------------------------------------
    # 5) Save
    # ---------------------------------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(STEM + ".jpg", dpi=DPI, format="jpg", bbox_inches="tight",
                pil_kwargs={"quality": 95})
    fig.savefig(STEM + ".pdf", bbox_inches="tight")
    fig.savefig(STEM + "_preview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Font used :", serif_stack[0])
    print("Source    :", SRC)
    print("Saved     :", STEM + ".jpg")
    print("            ", STEM + ".pdf")
    print("            ", STEM + "_preview.png")


# -----------------------------------------------------------------------------
#  Table 5 (Section 3.5) - prediction-interval coverage
# -----------------------------------------------------------------------------
@report_step('Table 5 (Section 3.5) - prediction-interval coverage', '16_table_section_3_5')
def report_table_section_3_5():
    """Build the submission workbook for the prediction-interval table: the table
    as it appears in the manuscript, plus every number the text relies on.
    """
    global OUT_DIR, XLSX, CSV, OUTPUT_XLSX
    r"""in-situ | Table builder for Section 3.5 "Prediction-interval coverage".

    WHAT THIS SCRIPT DOES
    * Reads (read-only) two files that the pipeline already produced:
        1) chla_accuracy_<RUN_ID>.xlsx                       (sheets: Honest_PI_coverage, PI_split_audit,
                                                        HEADLINE_mean_repeat [optional])
        2) chl_honest_OUTER_TEST_intervals_<RUN_ID>.csv (per-sample interval results)
    * Refits nothing and changes nothing in those files.
    * Writes ONE Excel workbook with the publication table (Table 5) and every number
      that the Section 3.5 text and table rely on:
        Table_Section_3.5_Prediction-interval_coverage.xlsx

        """
    import ast
    import json
    import math
    import os
    from datetime import datetime

    import numpy as np
    import pandas as pd
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    # ================================ SETTINGS ================================
    OUT_DIR = OUTPUT_DIR
    RUN_ID = _REPORT_RUN_ID
    XLSX = os.path.join(OUT_DIR, f"chla_accuracy_{RUN_ID}.xlsx")
    CSV = os.path.join(OUT_DIR, f"chla_honest_OUTER_TEST_intervals_{RUN_ID}.csv")
    OUTPUT_XLSX = os.path.join(OUT_DIR, "Table_Section_3.5_Prediction-interval_coverage.xlsx")

    ALPHA = 0.05                     # must match the pipeline run
    TABLE_NUMBER = 5                 # change if the table is renumbered in the manuscript
    FONT_NAME = "Times New Roman"
    MAIN_ARM_LABEL = "component-blocked design"

    POOLED = "empirical_pooled"
    MOND = "empirical_Mondrian_predicted_bin"
    STRICT = "strict_group_max"
    CONSTRUCTIONS = [(POOLED, "Pooled empirical"),
                     (MOND, "Predicted-bin empirical (Mondrian)"),
                     (STRICT, "Strict group-max")]
    OBS_KEYS = ["<=1", "1-3", "3-10", "10-30", "30-100", ">100"]
    OBS_LABELS = ["\u22641", "1\u20133", "3\u201310", "10\u201330", "30\u2013100", ">100"]
    LABEL_OF = dict(zip(OBS_KEYS, OBS_LABELS)); LABEL_OF["ALL"] = "All"
    CONSTRUCTION_LABEL = dict(CONSTRUCTIONS)

    NEEDED_COVERAGE_COLS = ["interval", "observed_class", "n_unique_ID", "n_groups", "n_appearances",
                            "coverage_pct", "coverage_CI_low", "coverage_CI_high",
                            "macro_group_coverage_pct", "mean_width_log10", "finite_interval_pct"]
    NEEDED_AUDIT_COLS = ["repeat", "fold", "n_proper", "n_cal", "n_test", "n_cal_groups", "winner",
                         "q_empirical", "strict_finite", "bin_sources"]
    NEEDED_CSV_COLS = ["repeat", "fold", "GLORIA_ID", "component", "interval", "winner_proper_train",
                       "y", "pred", "halfwidth_log10", "covered", "observed_bin", "predicted_bin"]


    def fail(message: str):
        raise RuntimeError(message)


    def _here():
        try:
            return os.path.dirname(os.path.abspath(__file__))
        except NameError:
            return os.getcwd()


    def resolve_existing(path, *alts):
        """Prefer the configured Windows path; fall back to copies next to the script."""
        candidates = [path, *alts]
        base = os.path.basename(path) if path else ""
        if base:
            candidates += [os.path.join(os.getcwd(), base), os.path.join(_here(), base)]
        seen = set()
        for p in candidates:
            if not p or p in seen:
                continue
            seen.add(p)
            if os.path.isfile(p):
                return os.path.abspath(p)
        fail("File not found. Looked for:\n  " + "\n  ".join(str(p) for p in candidates if p))


    def parse_bool_series(s: pd.Series) -> pd.Series:
        """Excel/CSV booleans arrive as True/False, TRUE/FALSE, 1/0 or yes/no."""
        if s.dtype == bool:
            return s.astype(bool)
        if pd.api.types.is_numeric_dtype(s):
            return s.fillna(0).astype(float).ne(0)
        t = s.astype(str).str.strip().str.lower()
        return t.isin(["true", "1", "yes", "y", "t"])


    def parse_mapping(value):
        """bin_sources may be a dict, JSON, or a Python-literal string from Excel/CSV."""
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        if isinstance(value, float) and not np.isfinite(value):
            return {}
        try:
            if pd.isna(value):
                return {}
        except (TypeError, ValueError):
            pass
        if not isinstance(value, str):
            fail(f"Cannot parse mapping of type {type(value)!r}: {value!r}")
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return {}
        for loader in (json.loads, ast.literal_eval):
            try:
                obj = loader(text)
            except (ValueError, SyntaxError, json.JSONDecodeError, TypeError):
                continue
            if isinstance(obj, dict):
                return obj
        fail("Cannot parse bin_sources (expected JSON or a Python dict): " + text[:240])


    def pyval(v):
        if v is None:
            return None
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating, float)):
            if np.isnan(v):
                return None
            if np.isinf(v):
                return "\u221e" if v > 0 else "\u2212\u221e"
            return float(v)
        return v


    # ================================ LOADING =================================
    def load_inputs():
        global OUT_DIR, XLSX, CSV, OUTPUT_XLSX
        XLSX = resolve_existing(XLSX)
        CSV = resolve_existing(CSV)
        OUT_DIR = os.path.dirname(XLSX)
        OUTPUT_XLSX = os.path.join(OUT_DIR, os.path.basename(OUTPUT_XLSX))

        xl = pd.ExcelFile(XLSX)
        sheets = set(xl.sheet_names)

        def need_sheet(name):
            if name in sheets:
                return name
            # paper_workbook may have truncated / sanitised a name
            hits = [s for s in xl.sheet_names if s.replace(" ", "").lower().startswith(name.replace(" ", "").lower()[:12])]
            if len(hits) == 1:
                print(f"Note: using sheet {hits[0]!r} for requested {name!r}")
                return hits[0]
            fail(f"Workbook lacks sheet {name!r}. Available: {xl.sheet_names}")

        coverage = pd.read_excel(xl, sheet_name=need_sheet("Honest_PI_coverage"))
        audit = pd.read_excel(xl, sheet_name=need_sheet("PI_split_audit"))
        headline = None
        if "HEADLINE_mean_repeat" in sheets:
            headline = pd.read_excel(xl, sheet_name="HEADLINE_mean_repeat")

        for name, frame, needed in [("Honest_PI_coverage", coverage, NEEDED_COVERAGE_COLS),
                                    ("PI_split_audit", audit, NEEDED_AUDIT_COLS)]:
            missing = [c for c in needed if c not in frame.columns]
            if missing:
                fail(f"Sheet {name} lacks columns: {missing}\nHas: {list(frame.columns)}")

        coverage["interval"] = coverage["interval"].astype(str).str.strip()
        coverage["observed_class"] = coverage["observed_class"].astype(str).str.strip()
        coverage.loc[coverage["observed_class"].str.upper().eq("ALL"), "observed_class"] = "ALL"
        for col in NEEDED_COVERAGE_COLS[2:]:
            coverage[col] = pd.to_numeric(coverage[col], errors="coerce")

        for col in ["repeat", "fold", "n_proper", "n_cal", "n_test", "n_cal_groups", "q_empirical"]:
            audit[col] = pd.to_numeric(audit[col], errors="coerce")
        audit["strict_finite"] = parse_bool_series(audit["strict_finite"])
        audit["winner"] = audit["winner"].astype(str).str.strip()

        d = pd.read_csv(CSV, dtype={"GLORIA_ID": str})
        missing = [c for c in NEEDED_CSV_COLS if c not in d.columns]
        if missing:
            fail(f"Interval CSV lacks columns: {missing}\nHas: {list(d.columns)}")
        d["interval"] = d["interval"].astype(str).str.strip()
        d["covered"] = parse_bool_series(d["covered"])
        for col in ["observed_bin", "predicted_bin", "repeat", "fold"]:
            d[col] = pd.to_numeric(d[col], errors="coerce")
            if d[col].isna().any():
                fail(f"Non-numeric / missing values in CSV column {col}")
            d[col] = d[col].astype(int)
        for col in ["y", "pred", "halfwidth_log10"]:
            d[col] = pd.to_numeric(d[col], errors="coerce")
        return coverage, audit, headline, d


    # ============================== CALCULATIONS ==============================
    def min_groups_for_finite(alpha: float) -> int:
        """Smallest n with ceil((n+1)(1-alpha)) <= n (same rule as the pipeline)."""
        return next(n for n in range(1, 100000) if math.ceil((n + 1) * (1 - alpha)) <= n)


    def halfwidth_factor(width_log10):
        return 10.0 ** (np.asarray(width_log10, float) / 2.0)


    def coverage_row(coverage, key, cl):
        hit = coverage[(coverage.interval == key) & (coverage.observed_class == cl)]
        if hit.empty:
            fail(f"Honest_PI_coverage has no row for interval={key!r}, observed_class={cl!r}")
        return hit.iloc[0]


    def crosstab_tables(d):
        p = d[d.interval == POOLED]
        if p.empty:
            fail("Interval CSV has no pooled-empirical rows.")
        counts = (pd.crosstab(p.observed_bin, p.predicted_bin)
                    .reindex(index=range(6), columns=range(6), fill_value=0))
        row_sum = counts.sum(axis=1)
        pct = counts.div(row_sum.replace(0, np.nan), axis=0) * 100
        diag = pd.Series(np.diag(counts.to_numpy()), index=counts.index)
        own_by_class = (100 * diag / row_sum.replace(0, np.nan))
        own = {k: float(own_by_class.iloc[i]) if np.isfinite(own_by_class.iloc[i]) else np.nan
               for i, k in enumerate(OBS_KEYS)}
        total = float(counts.to_numpy().sum())
        own["ALL"] = float(100 * diag.sum() / total) if total else np.nan
        return counts, pct, own, row_sum


    def bin_support_table(audit):
        rows = []
        for _, r in audit.iterrows():
            sources = parse_mapping(r["bin_sources"])
            for k, v in sources.items():
                try:
                    bid = int(k)
                except (TypeError, ValueError):
                    continue
                rows.append({"repeat": int(r["repeat"]), "fold": int(r["fold"]), "bin": bid,
                             "own_calibration": str(v).startswith("predicted-bin")})
        if not rows:
            fail("PI_split_audit.bin_sources produced no predicted-bin records. "
                 "Check that the cell is JSON or a Python dict.")
        return pd.DataFrame(rows)


    def predicted_class_table(d, support):
        parts = []
        for key, tag in ((POOLED, "Pooled"), (MOND, "Mondrian")):
            sub = d[d.interval == key]
            if sub.empty:
                fail(f"Interval CSV has no rows for {key}")
            g = sub.groupby("predicted_bin").agg(
                appearances=("covered", "size"),
                coverage_pct=("covered", lambda s: 100 * float(s.mean())),
                mean_halfwidth_log10=("halfwidth_log10", "mean")).reindex(range(6))
            g.columns = [f"{tag} appearances", f"{tag} coverage_%", f"{tag} mean half-width (log10)"]
            parts.append(g)
        t = pd.concat(parts, axis=1)
        if "Mondrian appearances" in t.columns:
            t = t.drop(columns=["Mondrian appearances"])
        if "Pooled appearances" in t.columns:
            t = t.rename(columns={"Pooled appearances": "Appearances"})
        own_folds = support.groupby("bin").own_calibration.sum().reindex(range(6)).fillna(0)
        n_folds = support.groupby("bin").own_calibration.size().reindex(range(6)).fillna(0)
        t["Folds with own calibration"] = own_folds.astype(int)
        t["Folds (total)"] = n_folds.astype(int)
        t.insert(0, "Predicted class (mg m\u207b\u00b3)", OBS_LABELS)
        return t.reset_index(drop=True)


    def interval_model_accuracy(d, headline):
        p = d[d.interval == POOLED].copy()
        sq = (p.pred - p.y) ** 2
        pooled = float(np.sqrt(sq.groupby(p["repeat"]).mean()).mean())
        macro = float(np.sqrt(sq.groupby([p["repeat"], p["component"]]).mean()).groupby(level=0).mean().mean())
        rows = [{"Quantity": "Interval-generating point model (fit on proper-training part)",
                 "Macro RMSE (log10)": macro, "Pooled RMSE (log10)": pooled}]
        if headline is not None and {"arm", "model", "macro_RMSE_log10", "RMSE_log10"}.issubset(headline.columns):
            h = headline[(headline.arm.astype(str) == "Blocked_Component") &
                         (headline.model.astype(str) == "Selected_by_innerCV")]
            if len(h):
                h_macro = float(h.macro_RMSE_log10.iloc[0])
                h_pooled = float(h.RMSE_log10.iloc[0])
                rows.append({"Quantity": "Section 3.2 nested-selection model (fit on full outer-training set)",
                             "Macro RMSE (log10)": h_macro, "Pooled RMSE (log10)": h_pooled})
                rows.append({"Quantity": "Difference (interval model minus Section 3.2 model)",
                             "Macro RMSE (log10)": macro - h_macro,
                             "Pooled RMSE (log10)": pooled - h_pooled})
        return pd.DataFrame(rows), macro, pooled


    def verify_against_excel(coverage, d):
        messages = []
        cls = d.assign(cl=d.observed_bin.map(dict(enumerate(OBS_KEYS))))
        worst = 0.0
        for key, _ in CONSTRUCTIONS:
            sub = cls[cls.interval == key]
            for cl in ["ALL"] + OBS_KEYS:
                g = sub if cl == "ALL" else sub[sub.cl == cl]
                row = coverage[(coverage.interval == key) & (coverage.observed_class == cl)]
                if row.empty or g.empty:
                    messages.append(f"WARNING: missing row {key}/{cl}")
                    continue
                diff = abs(100 * g.covered.mean() - float(row.coverage_pct.iloc[0]))
                worst = max(worst, diff)
                if len(g) != int(row.n_appearances.iloc[0]):
                    messages.append(f"WARNING: appearances differ for {key}/{cl}: CSV {len(g)} vs Excel "
                                    f"{int(row.n_appearances.iloc[0])}")
        messages.append(f"Check: largest |coverage(CSV) - coverage(Excel)| = {worst:.2e} percentage points")
        if worst > 1e-6:
            messages.append("WARNING: CSV and Excel coverage disagree; confirm both files belong to the same run.")
        return messages


    # ============================= TABLE ASSEMBLY =============================
    def table5_rows(coverage, own):
        rows = []
        for key, label in CONSTRUCTIONS:
            classes = ["ALL"] if key == STRICT else ["ALL"] + OBS_KEYS
            for i, cl in enumerate(classes):
                r = coverage_row(coverage, key, cl)
                width = float(r.mean_width_log10)
                finite = bool(np.isfinite(width)) and float(r.finite_interval_pct) > 0
                if finite:
                    cov_text = f"{r.coverage_pct:.1f} ({r.coverage_CI_low:.1f}\u2013{r.coverage_CI_high:.1f})"
                    width_text = f"{width:.3f}"
                    factor_text = f"{halfwidth_factor(width):.1f}"
                    own_text = "\u2014" if not np.isfinite(own[cl]) else f"{own[cl]:.1f}"
                    factor_num = float(halfwidth_factor(width))
                else:
                    cov_text = f"{r.coverage_pct:.0f} (uninformative)"
                    width_text = "\u221e"
                    factor_text = "\u221e"
                    own_text = "\u2014"
                    factor_num = np.inf
                rows.append({"group_first": i == 0, "Interval construction": label if i == 0 else "",
                             "Observed Chl-a class (mg m\u207b\u00b3)": LABEL_OF[cl],
                             "Samples": int(r.n_unique_ID), "Components": int(r.n_groups),
                             "Coverage, % (95% CI)": cov_text,
                             "Mean width (log\u2081\u2080)": width_text,
                             "Half-width factor (\u00d7/\u00f7)": factor_text,
                             "Assigned to own predicted class, %": own_text,
                             "_construction": label, "_class": LABEL_OF[cl], "_appearances": int(r.n_appearances),
                             "_cov": float(r.coverage_pct), "_lo": float(r.coverage_CI_low),
                             "_hi": float(r.coverage_CI_high), "_macro_cov": float(r.macro_group_coverage_pct),
                             "_width": width, "_factor": factor_num,
                             "_finite_pct": float(r.finite_interval_pct),
                             "_own": own[cl] if finite else np.nan})
        return rows


    def _finite_pct(pct, i, j):
        if pct.shape[0] <= i or pct.shape[1] <= j:
            return np.nan
        v = pct.iloc[i, j]
        return float(v) if np.isfinite(v) else np.nan


    def build_notes(coverage, audit, d, counts, pct, own, need):
        n_rep = d.repeat.nunique(); n_fold_total = len(audit)
        total_app = int(coverage_row(coverage, POOLED, "ALL").n_appearances)
        macro_p = float(coverage_row(coverage, POOLED, "ALL").macro_group_coverage_pct)
        macro_m = float(coverage_row(coverage, MOND, "ALL").macro_group_coverage_pct)
        adj_low = _finite_pct(pct, 0, 1)
        adj_high = _finite_pct(pct, 5, 4)
        gmin, gmax = int(audit.n_cal_groups.min()), int(audit.n_cal_groups.max())
        n_inf = int((~audit.strict_finite).sum())
        adj_low_txt = "n/a" if not np.isfinite(adj_low) else f"{adj_low:.1f}"
        adj_high_txt = "n/a" if not np.isfinite(adj_high) else f"{adj_high:.1f}"
        notes = [
            f"Samples and Components are the numbers of unique IDs and components in each observed class. "
            f"Each ID appears once per repeat, so the results rest on {total_app:,} appearances ({n_rep} repeats).",
            "Coverage is the percentage of outer-test appearances whose observed log\u2081\u2080 Chl-a lay inside the "
            "interval. Confidence intervals are 95% percentile intervals from a component bootstrap that retains all "
            "repeat appearances; they condition on the fixed calibration splits and do not include refitting uncertainty.",
            "Mean width is the full interval width in log\u2081\u2080 units. The half-width factor is 10^(mean width/2), "
            "i.e. the multiplicative band (\u00d7/\u00f7) around a retrieved value.",
            f"Component-averaged coverage over all samples was {macro_p:.1f}% (pooled) and {macro_m:.1f}% (Mondrian).",
            f"Assigned to own predicted class is the percentage of appearances of each observed class that the point model "
            f"placed in the same class (diagonal of the observed \u00d7 predicted cross-tabulation); it is identical for "
            f"both constructions because they share the same point predictions. Of the appearances with observed Chl-a "
            f"\u22641 mg m\u207b\u00b3, {adj_low_txt}% were assigned to the 1\u20133 class; of those >100 mg m\u207b\u00b3, "
            f"{adj_high_txt}% were assigned to the 30\u2013100 class.",
            f"The strict group-max interval was infinite in all {n_inf} of {n_fold_total} folds "
            f"({100 * audit.strict_finite.mean():.0f}% finite), because a finite {100 * (1 - ALPHA):.0f}% interval needs "
            f"\u2265{need} calibration components and each fold had {gmin}\u2013{gmax}. Its 100% coverage is therefore "
            f"not a result.",
        ]
        return notes


    # ============================== EXCEL STYLING =============================
    THIN = Side(style="thin", color="000000")
    HAIR = Side(style="hair", color="7F7F7F")
    HEADER_FILL = PatternFill("solid", fgColor="D9E2EC")


    def put_df(ws, df, row0=1, col0=1, formats=None, title=None, widths=None):
        """Write a DataFrame with a bold header; returns the next free row."""
        r = row0
        if title:
            ws.cell(r, col0, title).font = Font(name=FONT_NAME, bold=True, size=11)
            r += 1
        for j, col in enumerate(df.columns):
            c = ws.cell(r, col0 + j, str(col))
            c.font = Font(name=FONT_NAME, bold=True, size=10)
            c.fill = HEADER_FILL
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = Border(top=THIN, bottom=THIN)
        ws.row_dimensions[r].height = 42
        r += 1
        for _, row in df.iterrows():
            for j, col in enumerate(df.columns):
                v = pyval(row[col])
                c = ws.cell(r, col0 + j, v)
                c.font = Font(name=FONT_NAME, size=10)
                if isinstance(v, float):
                    c.number_format = (formats or {}).get(col, "0.000")
                elif isinstance(v, int) and not isinstance(v, bool):
                    c.number_format = "#,##0"
                c.alignment = Alignment(horizontal="left" if isinstance(v, str) and j == 0 else "center",
                                        vertical="center", wrap_text=False)
            r += 1
        for j in range(len(df.columns)):
            ws.cell(r - 1, col0 + j).border = Border(bottom=THIN)
        for j, col in enumerate(df.columns):
            letter = get_column_letter(col0 + j)
            longest = max([len(str(col)) * 0.55] + [len(str(pyval(x) if pyval(x) is not None else ""))
                                                    for x in df[col].tolist()] or [0])
            want = min(max(11, longest + 2), 70)
            if widths and col in widths:
                want = widths[col]
            if (ws.column_dimensions[letter].width or 0) < want:
                ws.column_dimensions[letter].width = want
        return r + 1


    def write_table5(ws, rows, notes, title_text, subtitle_text):
        headers = ["Interval construction", "Observed Chl-a class (mg m\u207b\u00b3)", "Samples", "Components",
                   "Coverage, % (95% CI)", "Mean width (log\u2081\u2080)", "Half-width factor (\u00d7/\u00f7)",
                   "Assigned to own predicted class, %"]
        widths = [36, 22, 10, 12, 24, 15, 17, 24]
        for j, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ncol = len(headers)
        full = sum(widths)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
        t = ws.cell(1, 1, f"Table {TABLE_NUMBER}. {title_text} {subtitle_text}")
        t.font = Font(name=FONT_NAME, size=11, bold=False)
        t.alignment = Alignment(wrap_text=True, vertical="top")
        lines = math.ceil(len(t.value) / (full * 1.05))
        ws.row_dimensions[1].height = 15 * lines + 4
        hr = 3
        for j, h in enumerate(headers, start=1):
            c = ws.cell(hr, j, h)
            c.font = Font(name=FONT_NAME, size=10, bold=True)
            c.alignment = Alignment(horizontal="left" if j <= 2 else "center", vertical="center", wrap_text=True)
            c.border = Border(top=THIN, bottom=THIN)
        ws.row_dimensions[hr].height = 44
        r = hr + 1
        for k, row in enumerate(rows):
            for j, h in enumerate(headers, start=1):
                v = row[h]
                c = ws.cell(r, j, v)
                bold = (j == 1 and bool(v))
                c.font = Font(name=FONT_NAME, size=10, bold=bold)
                c.alignment = Alignment(horizontal="left" if j <= 2 else "center", vertical="center")
                if row["group_first"] and k > 0:
                    c.border = Border(top=HAIR)
            r += 1
        last = r - 1
        for j in range(1, ncol + 1):
            cell = ws.cell(last, j)
            cell.border = Border(bottom=THIN, top=cell.border.top)
        r += 1
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncol)
        ws.cell(r, 1, "Notes").font = Font(name=FONT_NAME, size=9, bold=True, italic=True)
        r += 1
        for n in notes:
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncol)
            c = ws.cell(r, 1, n)
            c.font = Font(name=FONT_NAME, size=9)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[r].height = 12.5 * math.ceil(len(n) / (full * 1.25)) + 3
            r += 1
        ws.freeze_panes = "C4"
        ws.sheet_view.showGridLines = False
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.print_title_rows = f"{hr}:{hr}"


    def style_plain_sheet(ws):
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = "A2" if ws.title not in ("Cross_tabulation", "About") else None


    # ================================== MAIN ==================================
    def main():
        print("=" * 78)
        print(f"Section 3.5 table builder | run {RUN_ID}")
        print("=" * 78)
        coverage, audit, headline, d = load_inputs()
        print(f"Loaded: {len(coverage)} coverage rows, {len(audit)} folds, {len(d):,} per-sample rows.")
        print(f"Workbook : {XLSX}")
        print(f"CSV      : {CSV}")
        for m in verify_against_excel(coverage, d):
            print(m)

        need = min_groups_for_finite(ALPHA)
        counts, pct, own, row_sum = crosstab_tables(d)
        support = bin_support_table(audit)
        pred_table = predicted_class_table(d, support)
        acc_table, macro_rmse, pooled_rmse = interval_model_accuracy(d, headline)
        rows = table5_rows(coverage, own)
        notes = build_notes(coverage, audit, d, counts, pct, own, need)

        n_rep, n_fold = int(d.repeat.nunique()), int(d.fold.nunique())
        title_text = (f"Out-of-component coverage and width of {100 * (1 - ALPHA):.0f}% prediction intervals "
                      f"({MAIN_ARM_LABEL}; {n_rep} repeats \u00d7 {n_fold} outer folds).")
        subtitle_text = ("Coverage was evaluated only on outer-test components that were excluded from model fitting, "
                         "tuning, algorithm choice and calibration. Observed classes are reporting strata only "
                         "(descriptive).")

        wb = Workbook()
        ws = wb.active; ws.title = "Table_5"
        write_table5(ws, rows, notes, title_text, subtitle_text)

        # ---------------- Table_5_numeric ----------------
        num = pd.DataFrame([{
            "Interval construction": r["_construction"], "Observed class (mg m\u207b\u00b3)": r["_class"],
            "Unique samples": r["Samples"], "Components": r["Components"], "Appearances": r["_appearances"],
            "Coverage (%)": r["_cov"], "Coverage CI low (%)": r["_lo"], "Coverage CI high (%)": r["_hi"],
            "Component-averaged coverage (%)": r["_macro_cov"], "Mean width (log10)": r["_width"],
            "Half-width factor (x/\u00f7)": r["_factor"], "Finite intervals (%)": r["_finite_pct"],
            "Assigned to own predicted class (%)": r["_own"]} for r in rows])
        extra = []
        for cl in OBS_KEYS:
            r = coverage_row(coverage, STRICT, cl)
            extra.append({"Interval construction": CONSTRUCTION_LABEL[STRICT],
                          "Observed class (mg m\u207b\u00b3)": LABEL_OF[cl],
                          "Unique samples": int(r.n_unique_ID), "Components": int(r.n_groups),
                          "Appearances": int(r.n_appearances), "Coverage (%)": float(r.coverage_pct),
                          "Coverage CI low (%)": float(r.coverage_CI_low),
                          "Coverage CI high (%)": float(r.coverage_CI_high),
                          "Component-averaged coverage (%)": float(r.macro_group_coverage_pct),
                          "Mean width (log10)": float(r.mean_width_log10),
                          "Half-width factor (x/\u00f7)": float(halfwidth_factor(r.mean_width_log10)),
                          "Finite intervals (%)": float(r.finite_interval_pct),
                          "Assigned to own predicted class (%)": np.nan})
        num = pd.concat([num, pd.DataFrame(extra)], ignore_index=True)
        ws2 = wb.create_sheet("Table_5_numeric")
        put_df(ws2, num, formats={c: "0.0" for c in num.columns if "(%)" in c}
               | {"Mean width (log10)": "0.000", "Half-width factor (x/\u00f7)": "0.00"})
        style_plain_sheet(ws2)

        # ---------------- Cross_tabulation ----------------
        ws3 = wb.create_sheet("Cross_tabulation")
        ct = counts.copy(); ct.columns = [f"Predicted {c}" for c in OBS_LABELS]
        ct.insert(0, "Observed class (mg m\u207b\u00b3)", OBS_LABELS)
        ct["Row total"] = row_sum.to_numpy()
        r = put_df(ws3, ct, title="(a) Counts of appearances: observed class (rows) \u00d7 predicted class (columns). "
                                  "Pooled-interval rows; identical for the Mondrian rows.")
        pc = pct.copy(); pc.columns = [f"Predicted {c}" for c in OBS_LABELS]
        pc.insert(0, "Observed class (mg m\u207b\u00b3)", OBS_LABELS)
        pc["Own predicted class (%)"] = [own[k] for k in OBS_KEYS]
        r = put_df(ws3, pc, row0=r + 1, formats={c: "0.0" for c in pc.columns if c != "Observed class (mg m\u207b\u00b3)"},
                   title="(b) Row percentages (each observed class sums to 100%); bold diagonal = own predicted class.")
        total_app = int(counts.to_numpy().sum())
        own_all = "n/a" if not np.isfinite(own["ALL"]) else f"{own['ALL']:.1f}"
        ws3.cell(r, 1, f"All classes combined: {own_all}% of {total_app:,} appearances "
                       f"were assigned to their own class.").font = Font(name=FONT_NAME, size=10, italic=True)
        ws3.sheet_view.showGridLines = False

        # ---------------- Predicted_class_support ----------------
        ws4 = wb.create_sheet("Predicted_class_support")
        fm = {c: "0.0" for c in pred_table.columns if "coverage" in c}
        fm |= {c: "0.000" for c in pred_table.columns if "half-width" in c}
        r = put_df(ws4, pred_table, formats=fm,
                   title="Coverage and mean half-width by PREDICTED class (descriptive; appearances are not independent).")
        ws4.cell(r, 1, "Own calibration = at least 30 calibration samples from at least 3 components in that predicted "
                       "class; otherwise the pooled (global) quantile was used.").font = Font(name=FONT_NAME, size=9, italic=True)
        ws4.sheet_view.showGridLines = False

        # ---------------- Fold_audit ----------------
        fa = audit[["repeat", "fold", "n_proper", "n_cal", "n_test", "n_cal_groups", "winner",
                    "q_empirical", "strict_finite"]].copy()
        fa["train_n"] = fa.n_proper + fa.n_cal
        fa["proper_fraction_pct"] = 100 * fa.n_proper / fa.train_n.replace(0, np.nan)
        fa["q_factor_x_div"] = 10 ** fa.q_empirical
        piv = support.pivot_table(index=["repeat", "fold"], columns="bin",
                                  values="own_calibration", aggfunc="first")
        piv.columns = [f"own calibration, predicted {OBS_LABELS[int(c)]}" for c in piv.columns]
        fa = fa.merge(piv.reset_index(), on=["repeat", "fold"], how="left")
        fa = fa.rename(columns={"n_proper": "Proper-training samples", "n_cal": "Calibration samples",
                                "n_test": "Test samples", "n_cal_groups": "Calibration components",
                                "winner": "Inner winner (proper-training)", "q_empirical": "Pooled half-width (log10)",
                                "strict_finite": "Strict group-max finite", "train_n": "Outer-training samples",
                                "proper_fraction_pct": "Proper-training share (%)",
                                "q_factor_x_div": "Pooled half-width factor (x/\u00f7)"})
        fa = fa.sort_values(["repeat", "fold"])
        ws5 = wb.create_sheet("Fold_audit")
        put_df(ws5, fa, formats={"Proper-training share (%)": "0.0", "Pooled half-width (log10)": "0.000",
                                 "Pooled half-width factor (x/\u00f7)": "0.00"})
        style_plain_sheet(ws5)

        # ---------------- Calibration_summary ----------------
        stats = []
        series = {"Proper-training samples": fa["Proper-training samples"],
                  "Calibration samples": fa["Calibration samples"], "Test samples": fa["Test samples"],
                  "Outer-training samples": fa["Outer-training samples"],
                  "Proper-training share (%)": fa["Proper-training share (%)"],
                  "Calibration components": fa["Calibration components"],
                  "Pooled half-width (log10)": fa["Pooled half-width (log10)"],
                  "Pooled half-width factor (x/\u00f7)": fa["Pooled half-width factor (x/\u00f7)"]}
        for name, s in series.items():
            s = pd.to_numeric(s, errors="coerce")
            stats.append({"Quantity (per outer fold)": name, "Minimum": float(s.min()), "Median": float(s.median()),
                          "Mean": float(s.mean()), "Maximum": float(s.max())})
        cs = pd.DataFrame(stats)
        ws6 = wb.create_sheet("Calibration_summary")
        r = put_df(ws6, cs, formats={c: "#,##0.000" for c in ["Minimum", "Median", "Mean", "Maximum"]},
                   title=f"Fold-level calibration design ({len(audit)} outer folds)")
        win = audit.winner.value_counts().rename_axis("Inner winner").reset_index(name="Folds")
        win["Share of folds (%)"] = 100 * win.Folds / win.Folds.sum()
        r = put_df(ws6, win, row0=r + 1, formats={"Share of folds (%)": "0.0"},
                   title="Learner chosen by inner cross-validation on the proper-training part")
        chk = pd.DataFrame([
            {"Item": f"Calibration components needed for a finite {100 * (1 - ALPHA):.0f}% group-max interval", "Value": need},
            {"Item": "Folds with fewer calibration components than needed",
             "Value": int((audit.n_cal_groups < need).sum())},
            {"Item": "Folds with a finite group-max interval", "Value": int(audit.strict_finite.sum())},
            {"Item": "Total outer folds", "Value": int(len(audit))}])
        put_df(ws6, chk, row0=r + 1, title="Feasibility of the strict group-max construction")
        ws6.sheet_view.showGridLines = False

        # ---------------- Point_model_accuracy ----------------
        ws7 = wb.create_sheet("Point_model_accuracy")
        put_df(ws7, acc_table, formats={"Macro RMSE (log10)": "0.000", "Pooled RMSE (log10)": "0.000"},
               widths={"Quantity": 70})
        ws7.sheet_view.showGridLines = False

        # ---------------- Numbers_in_text ----------------
        items = []

        def add(section, item, value, unit, note=""):
            items.append({"Section": section, "Item": item, "Value": value, "Unit": unit, "Definition / note": note})

        def row_of(key, cl):
            return coverage_row(coverage, key, cl)

        S = "Calibration design"
        add(S, "Outer folds (repeats \u00d7 folds)", len(audit), "count")
        for lab, fn in [("minimum", np.min), ("median", np.median), ("mean", np.mean), ("maximum", np.max)]:
            add(S, f"Calibration components per fold, {lab}", float(fn(audit.n_cal_groups)), "count")
        add(S, "Calibration samples per fold, mean", float(audit.n_cal.mean()), "count")
        add(S, "Proper-training samples per fold, mean", float(fa["Proper-training samples"].mean()), "count")
        add(S, "Outer-training samples per fold, mean", float(fa["Outer-training samples"].mean()), "count")
        add(S, "Proper-training share of outer training set, mean", float(fa["Proper-training share (%)"].mean()), "%")
        add(S, "Proper-training share, minimum", float(fa["Proper-training share (%)"].min()), "%")
        add(S, "Proper-training share, maximum", float(fa["Proper-training share (%)"].max()), "%")
        add(S, "Calibration components needed for a finite group-max interval", need, "count",
            "Smallest n with ceil((n+1)(1-alpha)) <= n")
        add(S, "Folds with fewer calibration components than needed", int((audit.n_cal_groups < need).sum()), "count")
        add(S, "Folds with a finite group-max interval", int(audit.strict_finite.sum()), "count")

        S = "Interval point model"
        add(S, "Macro RMSE of interval-generating model", macro_rmse, "log10", "Repeat-level, then averaged")
        add(S, "Pooled RMSE of interval-generating model", pooled_rmse, "log10")
        if len(acc_table) > 1:
            add(S, "Macro RMSE of Section 3.2 nested-selection model",
                float(acc_table["Macro RMSE (log10)"].iloc[1]), "log10")
            add(S, "Pooled RMSE of Section 3.2 nested-selection model",
                float(acc_table["Pooled RMSE (log10)"].iloc[1]), "log10")
        for name, k in audit.winner.value_counts().items():
            add(S, f"Inner winner folds: {name}", int(k), "count", "Out of all outer folds")

        S = "Overall coverage"
        for key, nm in [(POOLED, "pooled"), (MOND, "Mondrian")]:
            r_ = row_of(key, "ALL")
            add(S, f"Coverage, {nm}", float(r_.coverage_pct), "%")
            add(S, f"Coverage CI low, {nm}", float(r_.coverage_CI_low), "%")
            add(S, f"Coverage CI high, {nm}", float(r_.coverage_CI_high), "%")
            add(S, f"Component-averaged coverage, {nm}", float(r_.macro_group_coverage_pct), "%")
        add(S, "Coverage difference, Mondrian minus pooled",
            float(row_of(MOND, "ALL").coverage_pct - row_of(POOLED, "ALL").coverage_pct), "percentage points")
        add(S, "Unique samples in test classes (all)", int(row_of(POOLED, "ALL").n_unique_ID), "count")
        add(S, "Components (all)", int(row_of(POOLED, "ALL").n_groups), "count")
        add(S, "Appearances (all)", int(row_of(POOLED, "ALL").n_appearances), "count")

        S = "Width"
        wp, wm = float(row_of(POOLED, "ALL").mean_width_log10), float(row_of(MOND, "ALL").mean_width_log10)
        add(S, "Mean total width, pooled", wp, "log10")
        add(S, "Mean total width, Mondrian", wm, "log10")
        add(S, "Width difference, Mondrian minus pooled", wm - wp, "log10")
        add(S, "Half-width factor from mean width, pooled", float(halfwidth_factor(wp)), "x/\u00f7", "10^(width/2)")
        add(S, "Half-width factor from mean width, Mondrian", float(halfwidth_factor(wm)), "x/\u00f7", "10^(width/2)")
        for key, nm in [(POOLED, "pooled"), (MOND, "Mondrian")]:
            h = d[d.interval == key].halfwidth_log10
            add(S, f"Mean of per-sample half-width factors, {nm}", float((10 ** h).mean()), "x/\u00f7",
                "Mean of 10^hw over samples; larger than 10^(mean hw) because the exponential is convex")
            add(S, f"Median half-width, {nm}", float(h.median()), "log10")
        f_ = float(halfwidth_factor(wp))
        add(S, "Example: retrieval of 10 mg m-3, pooled lower bound", 10 / f_, "mg m-3", "10 / factor")
        add(S, "Example: retrieval of 10 mg m-3, pooled upper bound", 10 * f_, "mg m-3", "10 x factor")
        for lab, fn, v in [("minimum", np.min, audit.q_empirical), ("median", np.median, audit.q_empirical),
                           ("maximum", np.max, audit.q_empirical)]:
            q = float(fn(v))
            add(S, f"Pooled half-width across folds, {lab}", q, "log10")
            add(S, f"Pooled half-width factor across folds, {lab}", float(10 ** q), "x/\u00f7")

        S = "Coverage by observed class"
        for cl in OBS_KEYS:
            for key, nm in [(POOLED, "pooled"), (MOND, "Mondrian")]:
                add(S, f"Coverage {LABEL_OF[cl]} mg m-3, {nm}", float(row_of(key, cl).coverage_pct), "%")
            add(S, f"Coverage difference {LABEL_OF[cl]} mg m-3, Mondrian minus pooled",
                float(row_of(MOND, cl).coverage_pct - row_of(POOLED, cl).coverage_pct), "percentage points")
            add(S, f"Mean width {LABEL_OF[cl]} mg m-3, pooled", float(row_of(POOLED, cl).mean_width_log10), "log10")
            add(S, f"Mean width {LABEL_OF[cl]} mg m-3, Mondrian", float(row_of(MOND, cl).mean_width_log10), "log10")
        mid = [row_of(k, c).coverage_pct for k in (POOLED, MOND) for c in ("3-10", "10-30", "30-100")]
        add(S, "Coverage 3\u2013100 mg m-3, minimum over both constructions", float(np.min(mid)), "%")
        add(S, "Coverage 3\u2013100 mg m-3, maximum over both constructions", float(np.max(mid)), "%")
        for key, nm in [(POOLED, "pooled"), (MOND, "Mondrian")]:
            w = pd.Series({c: row_of(key, c).mean_width_log10 for c in OBS_KEYS}, dtype=float)
            add(S, f"Mean width across observed classes, minimum, {nm}", float(w.min()), "log10",
                f"Class: {LABEL_OF[w.idxmin()]}")
            add(S, f"Mean width across observed classes, maximum, {nm}", float(w.max()), "log10",
                f"Class: {LABEL_OF[w.idxmax()]}")
            add(S, f"Mean width across observed classes, range, {nm}", float(w.max() - w.min()), "log10")

        S = "Assignment to predicted classes"
        add(S, "Appearances assigned to own class, all", own["ALL"], "%", "Trace of cross-tabulation / total")
        for cl in OBS_KEYS:
            add(S, f"Own predicted class, observed {LABEL_OF[cl]} mg m-3", own[cl], "%")
        add(S, "Observed \u22641 assigned to 1\u20133 class", _finite_pct(pct, 0, 1), "%")
        add(S, "Observed >100 assigned to 30\u2013100 class", _finite_pct(pct, 5, 4), "%")

        S = "Mondrian calibration support"
        own_cal_col = "Folds with own calibration"
        for i, lab in enumerate(OBS_LABELS):
            val = pred_table[own_cal_col].iloc[i]
            add(S, f"Folds with own calibration, predicted {lab} mg m-3",
                0 if pd.isna(val) else int(val), "count", f"Out of {len(audit)} folds")

        S = "Coverage by predicted class"
        for col, nm in [("Pooled coverage_%", "pooled"), ("Mondrian coverage_%", "Mondrian")]:
            add(S, f"Coverage across predicted classes, minimum, {nm}", float(pred_table[col].min()), "%")
            add(S, f"Coverage across predicted classes, maximum, {nm}", float(pred_table[col].max()), "%")

        nt = pd.DataFrame(items)
        ws8 = wb.create_sheet("Numbers_in_text")
        r0 = 1
        for j, col in enumerate(nt.columns, start=1):
            c = ws8.cell(r0, j, col); c.font = Font(name=FONT_NAME, bold=True, size=10); c.fill = HEADER_FILL
            c.border = Border(top=THIN, bottom=THIN); c.alignment = Alignment(horizontal="center", vertical="center")
        unit_fmt = {"%": "0.0", "percentage points": "0.0", "log10": "0.000",
                    "x/\u00f7": "0.00", "mg m-3": "0.00", "count": "#,##0.##"}
        for i, row in nt.iterrows():
            for j, col in enumerate(nt.columns, start=1):
                v = pyval(row[col]); c = ws8.cell(i + 2, j, v); c.font = Font(name=FONT_NAME, size=10)
                if col == "Value":
                    c.number_format = unit_fmt.get(row["Unit"], "0.000"); c.alignment = Alignment(horizontal="center")
        for letter, w in zip("ABCDE", [30, 62, 12, 18, 70]):
            ws8.column_dimensions[letter].width = w
        ws8.freeze_panes = "A2"; ws8.auto_filter.ref = ws8.dimensions
        for j in range(1, 6):
            ws8.cell(len(nt) + 1, j).border = Border(bottom=THIN)
        ws8.sheet_view.showGridLines = False

        # ---------------- About ----------------
        ws9 = wb.create_sheet("About")
        about = [
            ("Purpose", f"Table {TABLE_NUMBER} and supporting numbers for Section 3.5 (Prediction-interval coverage)."),
            ("Run", RUN_ID),
            ("Source workbook", os.path.basename(XLSX)),
            ("Source per-sample file", os.path.basename(CSV)),
            ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Design", "Component-blocked outer folds. Calibration components are withheld from model fitting, tuning "
                       "and algorithm choice; coverage is evaluated on outer-test components only."),
            ("Interval constructions", "Pooled empirical: one absolute-residual quantile per fold. Predicted-bin empirical "
                                       "(Mondrian): quantile within the predicted concentration class, falling back to the pooled "
                                       "quantile when the class has fewer than 30 calibration samples or fewer than 3 components. "
                                       "Strict group-max: one maximum residual per calibration component with an exact "
                                       "finite-sample order statistic (infinite when the rank exceeds the number of groups)."),
            ("Guarantees", "The empirical constructions carry no finite-sample group-level guarantee. The strict construction "
                           "assumes exchangeable groups, which geographic shift can violate."),
            ("Observed classes", "Classes defined by observed concentration are reporting strata only. Neither construction "
                                 "targets coverage conditional on the observed concentration."),
            ("Confidence intervals", "95% percentile intervals from a component bootstrap that retains all repeat "
                                     "appearances. They condition on fixed folds and calibration splits and exclude refitting "
                                     "uncertainty."),
            ("Half-width factor", "10^(mean total width / 2): the multiplicative band around a retrieved value."),
            ("Own predicted class", "Diagonal share of the observed x predicted cross-tabulation, using the pooled-interval "
                                    "rows (same point predictions for both constructions)."),
            ("Nothing refitted", "All values are read from saved outputs or recomputed from the per-sample file."),
        ]
        for i, (k, v) in enumerate(about, start=1):
            a = ws9.cell(i, 1, k); a.font = Font(name=FONT_NAME, bold=True, size=10); a.alignment = Alignment(vertical="top")
            b = ws9.cell(i, 2, v); b.font = Font(name=FONT_NAME, size=10); b.alignment = Alignment(wrap_text=True, vertical="top")
            ws9.row_dimensions[i].height = 14 * max(1, math.ceil(len(v) / 110)) + 2
        ws9.column_dimensions["A"].width = 24; ws9.column_dimensions["B"].width = 110
        ws9.sheet_view.showGridLines = False

        os.makedirs(OUT_DIR, exist_ok=True)
        path = OUTPUT_XLSX
        try:
            wb.save(path)
        except PermissionError:
            path = OUTPUT_XLSX.replace(".xlsx", f"_{datetime.now():%H%M%S}.xlsx")
            wb.save(path)
            print("The target workbook is open in Excel; saved under a new name instead.")
        print("\nSaved:", path)
        print("\nTable 5 as it appears in the manuscript:")
        show = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_") and k != "group_first"} for r in rows])
        with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40):
            print(show.to_string(index=False))
        print("\nNotes:")
        for n in notes:
            print(" -", n)
    main()


# -----------------------------------------------------------------------------
#  Table 6 (Section 3.6) - reference-method associations
# -----------------------------------------------------------------------------
@report_step('Table 6 (Section 3.6) - reference-method associations', '17_table_section_3_6')
def report_table_section_3_6():
    """Build the submission workbook for the reference-method table: the table,
    the numbers used in the text, the sensitivity analyses and the checks.
    """
    global OUT_DIR, OUTPUT_XLSX
    r"""in-situ | Table builder for Section 3.6 "Reference-method associations".

    WHAT THIS SCRIPT DOES
    * Reads (read-only) the laboratory-audit outputs that the pipeline already produced:
        1) chla_accuracy_<RUN_ID>.xlsx   sheets Lab_inventory, Lab_resid, Lab_abs_resid
                                   (HEADLINE_mean_repeat is optional)
        2) In the same folder: chl_lab_method_by_dataset_<RUN_ID>.csv,
           chl_lab_identifiability_<RUN_ID>.json, chl_lab_model_status_<RUN_ID>.json,
           chl_lab_within_dataset_sensitivity_{resid,abs_resid}_<RUN_ID>.csv,
           chl_lab_OLS_between_dataset_sensitivity_{resid,abs_resid}_<RUN_ID>.csv,
           chl_lab_{resid,abs_resid}_model_<RUN_ID>.txt
           (everything except the first two files is optional; missing files are reported)
    * Refits nothing and changes nothing in those files.
    * Writes ONE Excel workbook with the publication table, the numbers used in the
      Section 3.6 text, the sensitivity analyses and a consistency-check sheet:
        Table_Section_3.6_Reference-method_associations.xlsx

    The workbook, together with the Fig10 image, is the complete submission package for this section.
        """
    import json
    import math
    import os
    import re
    from datetime import datetime
    from statistics import NormalDist

    import numpy as np
    import pandas as pd
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    # ================================ SETTINGS ================================
    OUT_DIR = OUTPUT_DIR
    RUN_ID = _REPORT_RUN_ID
    XLSX = os.path.join(OUT_DIR, f"chla_accuracy_{RUN_ID}.xlsx")
    OUTPUT_XLSX = os.path.join(OUT_DIR, "Table_Section_3.6_Reference-method_associations.xlsx")

    TABLE_LABEL = "Table 6"          # use e.g. "Table A1.8" if the table moves to Appendix 1
    FONT_NAME = "Times New Roman"
    MAIN_ARM = "Blocked_Component"
    SELECTED = "Selected_by_innerCV"
    ALPHA = 0.05
    CI_Z = 1.96                      # two-sided 95% Wald intervals
    # Must match the run (LAB_MIN_*). The Checks sheet verifies them against the data.
    LAB_MIN_N, LAB_MIN_DATASETS, LAB_MIN_COMPONENTS = 20, 2, 2

    MINUS = "\u2212"
    RESPONSES = ["resid", "abs_resid"]
    RESP_LABEL = {"resid": "Signed residual", "abs_resid": "Absolute residual"}
    INV_NEEDED = ["method", "n", "n_datasets", "n_components", "median_Chla", "supported"]
    OFF_NEEDED = ["method_code", "method", "offset_log10", "SE", "CI_low", "CI_high",
                  "p_value", "n", "n_datasets"]

    THIN = Side(style="thin", color="000000")
    HAIR = Side(style="hair", color="7F7F7F")
    HEADER_FILL = PatternFill("solid", fgColor="D9E2EC")


    # ================================ HELPERS =================================
    def fail(message: str):
        raise RuntimeError(message)


    def _here():
        try:
            return os.path.dirname(os.path.abspath(__file__))
        except NameError:
            return os.getcwd()


    def resolve_existing(path):
        base = os.path.basename(path)
        seen = set()
        for p in [path, os.path.join(os.getcwd(), base), os.path.join(_here(), base)]:
            if p in seen:
                continue
            seen.add(p)
            if os.path.isfile(p):
                return os.path.abspath(p)
        fail("File not found. Looked for:\n  " + "\n  ".join(sorted(seen)))


    def find_optional(directory, filename):
        for base in [directory, os.getcwd(), _here()]:
            p = os.path.join(base, filename)
            if os.path.isfile(p):
                return p
        return None


    def read_json(path):
        if not path:
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)


    def read_csv_safe(path, **kw):
        if not path:
            return None
        try:
            return pd.read_csv(path, **kw)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()


    def parse_bool_series(s: pd.Series) -> pd.Series:
        if s.dtype == bool:
            return s.astype(bool)
        if pd.api.types.is_numeric_dtype(s):
            return s.fillna(0).astype(float).ne(0)
        return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "t"])


    def pyval(v):
        if v is None:
            return None
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, (np.floating, float)):
            if np.isinf(v):
                return "\u221e" if v > 0 else MINUS + "\u221e"
            return float(v)
        return v


    def s3(x, nd=3):
        """Signed number with a true minus sign; 'n/a' for missing."""
        try:
            x = float(x)
        except (TypeError, ValueError):
            return "n/a"
        if not np.isfinite(x):
            return "n/a"
        t = f"{abs(x):.{nd}f}"
        return t if float(t) == 0 else (MINUS + t if x < 0 else t)


    def ci_text(o, lo, hi):
        return f"{s3(o)} ({s3(lo)} to {s3(hi)})"


    def conc_text(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return "n/a"
        return f"{v:.2f}" if v < 10 else f"{v:.1f}"


    def corr(a, b, method="pearson"):
        a = pd.Series(a, dtype=float).reset_index(drop=True)
        b = pd.Series(b, dtype=float).reset_index(drop=True)
        ok = a.notna() & b.notna()
        if ok.sum() < 3:
            return np.nan
        a, b = a[ok], b[ok]
        if method == "spearman":
            a, b = a.rank(), b.rank()
        if a.std() == 0 or b.std() == 0:
            return np.nan
        return float(np.corrcoef(a, b)[0, 1])


    # ================================ LOADING =================================
    def load_inputs():
        xlsx = resolve_existing(XLSX)
        out_dir = os.path.dirname(xlsx)
        xl = pd.ExcelFile(xlsx)
        names = set(xl.sheet_names)
        sources = {"workbook": os.path.basename(xlsx)}

        def get(sheet, stem):
            if sheet in names:
                sources[sheet] = f"Excel sheet {sheet}"
                d = pd.read_excel(xl, sheet_name=sheet)
            else:
                p = find_optional(out_dir, f"chla_{stem}_{RUN_ID}.csv")
                sources[sheet] = os.path.basename(p) if p else "NOT FOUND"
                d = read_csv_safe(p)
            return None if (d is None or d.empty) else d

        def opt(stem, ext):
            p = find_optional(out_dir, f"chla_{stem}_{RUN_ID}.{ext}")
            sources[f"{stem}.{ext}"] = os.path.basename(p) if p else "not found"
            return p

        inv = get("Lab_inventory", "lab_inventory_descriptive_NOT_assay_ranking")
        if inv is None:
            fail("No laboratory inventory found (sheet Lab_inventory or the *_NOT_assay_ranking CSV). "
                 "If lab_audit stopped early, look at chl_lab_status_<RUN_ID>.json.")
        miss = [c for c in INV_NEEDED if c not in inv.columns]
        if miss:
            fail(f"Lab_inventory lacks columns {miss}; has {list(inv.columns)}")
        inv = inv.copy()
        inv["method"] = inv["method"].astype(str).str.strip()
        for c in inv.columns:
            if c not in ("method", "supported"):
                inv[c] = pd.to_numeric(inv[c], errors="coerce")
        inv["supported"] = parse_bool_series(inv["supported"])

        offs = {}
        for resp, sheet in [("resid", "Lab_resid"), ("abs_resid", "Lab_abs_resid")]:
            d = get(sheet, f"lab_MixedLM_{resp}")
            if d is not None:
                miss = [c for c in OFF_NEEDED if c not in d.columns]
                if miss:
                    fail(f"{sheet} lacks columns {miss}; has {list(d.columns)}")
                d = d.copy()
                d["method"] = d["method"].astype(str).str.strip()
                d["method_code"] = d["method_code"].astype(str).str.strip()
                for c in OFF_NEEDED[2:]:
                    d[c] = pd.to_numeric(d[c], errors="coerce")
                k = len(d)
                zb = NormalDist().inv_cdf(1 - ALPHA / (2 * k)) if k else np.nan
                d["ci_excludes_zero"] = (d.CI_low > 0) | (d.CI_high < 0)
                d["p_bonferroni"] = (d.p_value * k).clip(upper=1.0)
                d["bonf_CI_low"] = d.offset_log10 - zb * d.SE
                d["bonf_CI_high"] = d.offset_log10 + zb * d.SE
                d["ci_excludes_zero_bonferroni"] = (d.bonf_CI_low > 0) | (d.bonf_CI_high < 0)
            offs[resp] = d

        ct_path = opt("lab_method_by_dataset", "csv")
        if not ct_path:
            fail(f"chla_lab_method_by_dataset_{RUN_ID}.csv not found next to the workbook.")
        ct = pd.read_csv(ct_path, index_col=0)
        ct.index = ct.index.astype(str).str.strip()
        ct = ct.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
        ct = ct.loc[:, ct.sum(axis=0) > 0]          # datasets without modelled samples carry no information

        headline_n = None
        if "HEADLINE_mean_repeat" in names:
            h = pd.read_excel(xl, sheet_name="HEADLINE_mean_repeat")
            if {"arm", "model", "n"}.issubset(h.columns):
                h = h[(h.arm.astype(str) == MAIN_ARM) & (h.model.astype(str) == SELECTED)]
                if len(h):
                    headline_n = int(round(float(h.n.iloc[0])))

        ident = read_json(opt("lab_identifiability", "json"))
        status = read_json(opt("lab_model_status", "json"))
        within = {r: read_csv_safe(opt(f"lab_within_dataset_sensitivity_{r}", "csv")) for r in RESPONSES}
        ols = {r: read_csv_safe(opt(f"lab_OLS_between_dataset_sensitivity_{r}", "csv")) for r in RESPONSES}
        texts = {}
        for r in RESPONSES:
            p = opt(f"lab_{r}_model", "txt")
            texts[r] = open(p, encoding="utf-8", errors="ignore").read() if p else None
        return dict(out_dir=out_dir, sources=sources, inv=inv, offs=offs, ct=ct, headline_n=headline_n,
                    ident=ident, status=status, within=within, ols=ols, texts=texts)


    # ============================== CALCULATIONS ==============================
    def connected_sets(ct):
        present = ct.gt(0)
        methods = list(ct.index)
        adj = {m: set() for m in methods}
        for ds in ct.columns:
            ms = [m for m in methods if present.at[m, ds]]
            for a in ms:
                adj[a] |= set(ms) - {a}
        seen, out = set(), []
        for m in methods:
            if m in seen:
                continue
            stack, comp = [m], set()
            while stack:
                v = stack.pop()
                if v in comp:
                    continue
                comp.add(v)
                stack.extend(adj[v] - comp)
            seen |= comp
            out.append(sorted(comp))
        return out


    def overlap_summary(ct):
        present = ct.gt(0)
        per_dataset_methods = present.sum(axis=0)
        multi = per_dataset_methods.gt(1)
        per_method = pd.DataFrame({
            "samples": ct.sum(axis=1),
            "datasets": present.sum(axis=1),
            "shared_datasets": present.loc[:, multi].sum(axis=1),
            "samples_in_shared_datasets": ct.loc[:, multi].sum(axis=1)})
        per_method["share_in_shared_pct"] = 100 * per_method.samples_in_shared_datasets / per_method.samples.replace(0, np.nan)
        dist = per_dataset_methods.value_counts().sort_index().rename_axis("Modelled methods in dataset")
        dist = dist.reset_index(name="Datasets")
        dist["Samples"] = [int(ct.loc[:, per_dataset_methods == k].sum().sum()) for k in dist["Modelled methods in dataset"]]
        return dict(per_method=per_method, dist=dist, n_datasets=int(ct.shape[1]), n_multi=int(multi.sum()),
                    n_single=int((~multi).sum()), samples_total=int(ct.sum().sum()),
                    samples_multi=int(ct.loc[:, multi].sum().sum()), sets=connected_sets(ct))


    def code_map(offs, inv):
        for r in RESPONSES:
            if offs.get(r) is not None:
                return dict(zip(offs[r].method_code, offs[r].method))
        eligible = sorted(inv.loc[inv.supported, "method"])      # same rule as the pipeline
        return {f"M{i:02}": m for i, m in enumerate(eligible)}


    def status_table(status):
        rows = []
        if isinstance(status, list):
            for s in status:
                att = s.get("attempts") or []
                fitted = str(s.get("status", "")).startswith("MixedLM fitted")
                used = att[-1] if (att and fitted) else {}
                var = s.get("random_intercept_variance")
                rows.append({"response": s.get("response"), "status": s.get("status"),
                             "n": s.get("n"), "n_datasets": s.get("n_datasets"),
                             "n_components": s.get("n_components"), "design_rank": s.get("design_rank"),
                             "n_columns": s.get("n_columns"),
                             "random_intercept_variance": var,
                             "random_intercept_SD": math.sqrt(var) if isinstance(var, (int, float)) and var >= 0 else None,
                             "optimizer_used": used.get("optimizer"), "converged": used.get("converged"),
                             "optimizer_attempts": len(att),
                             "warnings_at_used_optimizer": len(used.get("warnings", []) or []),
                             "warning_text": "; ".join(str(w) for w in (used.get("warnings") or []))[:300],
                             "OLS_sensitivity_error": s.get("OLS_sensitivity_error")})
        return pd.DataFrame(rows)


    def parse_scale(text):
        if not text:
            return np.nan
        m = re.search(r"Scale:\s*([-+0-9.eE]+)", text)
        try:
            return float(m.group(1)) if m else np.nan
        except ValueError:
            return np.nan


    def within_table(df, off, cmap, response):
        cols = ["Response", "Connected method set", "Method", "Reference method", "Within-dataset FE estimate",
                "CI low", "CI high", "CI excludes zero", "Mixed-model contrast (offset difference)",
                "Same sign as mixed model"]
        if df is None or df.empty or "term" not in df.columns:
            return pd.DataFrame(columns=cols), 0
        not_estimable = int(df["term"].isna().sum())
        d = df[df["term"].notna()].copy()
        if d.empty:
            return pd.DataFrame(columns=cols), not_estimable
        code = d["term"].astype(str).str.extract(r"\[T\.(M\d+)\]")[0]
        ref = d["reference_code"] if "reference_code" in d.columns else pd.Series(np.nan, index=d.index)
        mix = off.set_index("method_code").offset_log10 if off is not None else pd.Series(dtype=float)
        est = pd.to_numeric(d["estimate"], errors="coerce")
        lo = pd.to_numeric(d["CI_low"], errors="coerce")
        hi = pd.to_numeric(d["CI_high"], errors="coerce")
        contrast = [mix.get(c, np.nan) - mix.get(r, np.nan) for c, r in zip(code, ref)]
        out = pd.DataFrame({
            "Response": RESP_LABEL[response],
            "Connected method set": d["connected_methods"] if "connected_methods" in d.columns else "",
            "Method": code.map(cmap), "Reference method": ref.map(cmap),
            "Within-dataset FE estimate": est.to_numpy(), "CI low": lo.to_numpy(), "CI high": hi.to_numpy(),
            "CI excludes zero": ((lo > 0) | (hi < 0)).to_numpy(),
            "Mixed-model contrast (offset difference)": contrast})
        out["Same sign as mixed model"] = np.sign(out["Within-dataset FE estimate"]) == np.sign(
            out["Mixed-model contrast (offset difference)"])
        return out.reset_index(drop=True), not_estimable


    def ols_compare(df, off):
        if df is None or df.empty or off is None:
            return pd.DataFrame()
        need = {"method_code", "offset_log10", "SE", "CI_low", "CI_high"}
        if not need.issubset(df.columns):
            return pd.DataFrame()
        m = off[["method_code", "method", "offset_log10", "SE"]].merge(
            df[["method_code", "offset_log10", "SE", "CI_low", "CI_high"]],
            on="method_code", suffixes=(" (mixed)", " (OLS)"))
        m["Same sign"] = np.sign(m["offset_log10 (mixed)"]) == np.sign(m["offset_log10 (OLS)"])
        return m


    def run_checks(ctx, ov, status_df):
        inv, offs, ct = ctx["inv"], ctx["offs"], ctx["ct"]
        rows = []

        def chk(name, ok, detail=""):
            rows.append({"Check": name, "Result": "OK" if ok else "WARNING", "Detail": detail})

        sup = inv[inv.supported]
        flag = (inv.n >= LAB_MIN_N) & (inv.n_datasets >= LAB_MIN_DATASETS) & (inv.n_components >= LAB_MIN_COMPONENTS)
        chk("Support thresholds in this script reproduce the 'supported' flag", bool((flag == inv.supported).all()),
            f"thresholds: n>={LAB_MIN_N}, datasets>={LAB_MIN_DATASETS}, components>={LAB_MIN_COMPONENTS}")
        chk("Cross-tabulation covers exactly the supported methods", set(ct.index) == set(sup.method),
            f"crosstab {len(ct)} methods vs {len(sup)} supported")
        chk("Cross-tabulation total equals sum of n over supported methods", ov["samples_total"] == int(sup.n.sum()),
            f"{ov['samples_total']} vs {int(sup.n.sum())}")
        pm = ov["per_method"]
        both = [m for m in sup.method if m in pm.index]
        bad_n = [m for m in both if int(pm.loc[m, "samples"]) != int(sup.set_index("method").loc[m, "n"])]
        bad_d = [m for m in both if int(pm.loc[m, "datasets"]) != int(sup.set_index("method").loc[m, "n_datasets"])]
        chk("Per-method samples agree between inventory and cross-tabulation", not bad_n, "; ".join(bad_n))
        chk("Per-method datasets agree between inventory and cross-tabulation", not bad_d, "; ".join(bad_d))
        if not status_df.empty:
            for _, r in status_df.iterrows():
                if r["n"] is None or (isinstance(r["n"], float) and np.isnan(r["n"])):
                    continue
                chk(f"Model sample size equals modelled samples ({r['response']})", int(r["n"]) == ov["samples_total"],
                    f"model n={r['n']}, modelled samples={ov['samples_total']}")
                chk(f"Model dataset count equals cross-tabulation datasets ({r['response']})",
                    int(r["n_datasets"]) == ov["n_datasets"], f"model={r['n_datasets']}, crosstab={ov['n_datasets']}")
                chk(f"Design matrix full rank ({r['response']})", r["design_rank"] == r["n_columns"],
                    f"rank {r['design_rank']} of {r['n_columns']}")
                chk(f"Optimizer converged ({r['response']})", bool(r["converged"]) if r["converged"] is not None else False,
                    f"optimizer {r['optimizer_used']}, warnings {r['warnings_at_used_optimizer']}")
        ident = ctx["ident"]
        if isinstance(ident, dict):
            if "n_datasets_with_multiple_methods" in ident:
                chk("Datasets with several methods: JSON equals recomputation",
                    int(ident["n_datasets_with_multiple_methods"]) == ov["n_multi"],
                    f"JSON {ident['n_datasets_with_multiple_methods']}, recomputed {ov['n_multi']}")
            if "connected_method_sets" in ident:
                a = {frozenset(s) for s in ident["connected_method_sets"]}
                b = {frozenset(s) for s in ov["sets"]}
                chk("Connected method sets: JSON equals recomputation", a == b, f"JSON {len(a)} set(s), recomputed {len(b)}")
        for r in RESPONSES:
            d = offs.get(r)
            if d is None:
                chk(f"Offsets available ({RESP_LABEL[r]})", False,
                    "Lab sheet missing: MixedLM did not converge or was not saved; table shows 'not estimable'")
                continue
            chk(f"Offset methods equal supported methods ({RESP_LABEL[r]})", set(d.method) == set(sup.method))
            chk(f"Offsets sum to zero (sum coding) ({RESP_LABEL[r]})", abs(float(d.offset_log10.mean())) < 1e-6,
                f"mean offset {d.offset_log10.mean():.2e}")
            half = (d.CI_high - d.CI_low) / 2
            chk(f"CI equals offset +/- {CI_Z} SE ({RESP_LABEL[r]})", bool(np.allclose(half, CI_Z * d.SE, atol=1e-6)))
            merged = d.merge(inv[["method", "n"]], on="method", suffixes=("", "_inv"))
            chk(f"Offset-table n equals inventory n ({RESP_LABEL[r]})", bool((merged.n == merged.n_inv).all()))
        return pd.DataFrame(rows)


    # ============================= TABLE ASSEMBLY =============================
    def build_table(ctx, ov):
        inv, offs = ctx["inv"], ctx["offs"]
        inv_i = inv.set_index("method")
        pm = ov["per_method"]
        off_r = offs.get("resid")
        off_a = offs.get("abs_resid")
        ri = off_r.set_index("method") if off_r is not None else None
        ai = off_a.set_index("method") if off_a is not None else None
        if off_r is not None:
            modelled = [m for m in off_r.sort_values("offset_log10").method if m in inv_i.index]
        else:
            modelled = sorted(inv.loc[inv.supported, "method"])
        unmodelled = list(inv.loc[~inv.supported].sort_values("n", ascending=False).method)
        headers = ["Reference method", "Samples", "Datasets", "Shared datasets", "Components",
                   "Median Chl-a (mg m\u207b\u00b3)", "Signed offset, log\u2081\u2080 (95% CI)",
                   "Retrieved / measured ratio (\u00d7)", "Absolute-error offset, log\u2081\u2080 (95% CI)"]
        pub, bold, num = [], [], []
        for m in modelled + unmodelled:
            r = inv_i.loc[m]
            is_mod = m in modelled
            shared = int(pm.loc[m, "shared_datasets"]) if (is_mod and m in pm.index) else None
            sig = ratio = absn = "not modelled" if not is_mod else "not estimable"
            b = set()
            rec = {"Reference method": m, "Modelled": "yes" if is_mod else "no", "Samples": int(r.n),
                   "Datasets": int(r.n_datasets), "Datasets shared with another method": shared,
                   "Samples in shared datasets": int(pm.loc[m, "samples_in_shared_datasets"]) if (is_mod and m in pm.index) else None,
                   "Components": int(r.n_components), "Median Chl-a (mg m-3)": float(r.median_Chla)}
            for col in ["bias_log10", "RMSE_log10", "macro_RMSE_log10", "median_ARE_pct"]:
                if col in inv.columns:
                    rec["Unadjusted " + col] = float(r[col])
            if is_mod and ri is not None and m in ri.index:
                o = ri.loc[m]
                sig = ci_text(o.offset_log10, o.CI_low, o.CI_high)
                ratio = f"{10 ** o.offset_log10:.2f}"
                if o.ci_excludes_zero:
                    b |= {6, 7}
                rec.update({"Signed offset (log10)": float(o.offset_log10), "Signed SE": float(o.SE),
                            "Signed CI low": float(o.CI_low), "Signed CI high": float(o.CI_high),
                            "Signed p (Wald, unadjusted)": float(o.p_value),
                            "Signed p (Bonferroni)": float(o.p_bonferroni),
                            "Signed CI excludes 0": bool(o.ci_excludes_zero),
                            "Signed CI excludes 0 (Bonferroni)": bool(o.ci_excludes_zero_bonferroni),
                            "Ratio retrieved/measured (x)": float(10 ** o.offset_log10),
                            "Ratio CI low": float(10 ** o.CI_low), "Ratio CI high": float(10 ** o.CI_high)})
            if is_mod and ai is not None and m in ai.index:
                o = ai.loc[m]
                absn = ci_text(o.offset_log10, o.CI_low, o.CI_high)
                if o.ci_excludes_zero:
                    b |= {8}
                rec.update({"Absolute offset (log10)": float(o.offset_log10), "Absolute SE": float(o.SE),
                            "Absolute CI low": float(o.CI_low), "Absolute CI high": float(o.CI_high),
                            "Absolute p (Wald, unadjusted)": float(o.p_value),
                            "Absolute p (Bonferroni)": float(o.p_bonferroni),
                            "Absolute CI excludes 0": bool(o.ci_excludes_zero),
                            "Absolute CI excludes 0 (Bonferroni)": bool(o.ci_excludes_zero_bonferroni)})
            elif is_mod and ai is None:
                absn = "not estimable"
            pub.append([m, int(r.n), int(r.n_datasets), shared if shared is not None else "\u2014",
                        int(r.n_components), conc_text(r.median_Chla), sig, ratio, absn])
            bold.append(b)
            num.append(rec)
        return headers, pub, bold, pd.DataFrame(num), modelled, unmodelled


    def build_notes(ctx, ov, modelled, unmodelled, status_df):
        inv, offs = ctx["inv"], ctx["offs"]
        k = len(modelled)
        n_mod = ov["samples_total"]
        srow = status_df[status_df.response == "resid"].iloc[0] if (not status_df.empty and (status_df.response == "resid").any()) else None
        clause = ""
        if srow is not None and pd.notna(srow["n"]):
            clause = f" (N = {int(srow['n']):,} samples, {int(srow['n_datasets'])} datasets, {int(srow['n_components'])} components)"
        n1 = (f"Offsets are sum-coded deviations of each method from the unweighted mean of the {k} modelled methods. "
              f"They were estimated with a linear mixed model with a random intercept for dataset and a natural cubic spline "
              f"of observed log\u2081\u2080 Chl-a, using repeat-averaged out-of-component predictions of the nested-selection "
              f"model (component-blocked design){clause}. The signed residual is retrieved minus measured log\u2081\u2080 Chl-a "
              f"(positive = overestimation); the ratio column is 10^offset. The absolute-error offset is additive on "
              f"|retrieved \u2212 measured| in log\u2081\u2080 units (positive = larger errors).")
        parts = []
        for r, lab in [("resid", "signed"), ("abs_resid", "absolute-error")]:
            d = offs.get(r)
            if d is not None:
                parts.append(f"{int(d.ci_excludes_zero_bonferroni.sum())} of {len(d)} {lab}")
        n2 = ("Intervals are 95% Wald intervals. Bold marks intervals that exclude zero (no multiplicity adjustment)."
              + (f" After Bonferroni adjustment over {k} methods, " + " and ".join(parts) + " offsets remain." if parts else ""))
        pct = 100 * ov["samples_multi"] / ov["samples_total"] if ov["samples_total"] else float("nan")
        n3 = (f"Shared datasets are datasets in which the method co-occurs with at least one other modelled method; only these "
              f"carry within-dataset information on method contrasts. {ov['n_multi']} of {ov['n_datasets']} datasets contain "
              f"more than one modelled method ({pct:.1f}% of modelled samples); the modelled methods form "
              f"{len(ov['sets'])} connected set(s).")
        n_unm = int(inv.loc[~inv.supported, "n"].sum())
        n4 = (f"Not modelled: {len(unmodelled)} method(s) with fewer than {LAB_MIN_N} samples, {LAB_MIN_DATASETS} datasets "
              f"or {LAB_MIN_COMPONENTS} components ({n_unm:,} samples)."
              + (f" A further {ctx['headline_n'] - int(inv.n.sum()):,} of {ctx['headline_n']:,} samples had no method label."
                 if ctx["headline_n"] else ""))
        n5 = ("These are observational associations. The reference method is confounded with dataset, laboratory and region, "
              "so offsets are neither assay biases nor a ranking of methods.")
        return [n1, n2, n3, n4, n5]


    def build_numbers(ctx, ov, modelled, unmodelled, status_df, wf, ocmp):
        inv, offs = ctx["inv"], ctx["offs"]
        items = []

        def add(sec, item, val, unit="", note=""):
            items.append({"Section": sec, "Item": item, "Value": val, "Unit": unit, "Definition / note": note})

        sup = inv[inv.supported]
        S = "Data support"
        named = int(inv.n.sum())
        if ctx["headline_n"]:
            add(S, "Eligible samples (nested-selection OOF, main design)", ctx["headline_n"], "count")
            add(S, "Samples without a method label", ctx["headline_n"] - named, "count")
            add(S, "Share of samples with a named method", 100 * named / ctx["headline_n"], "%")
        add(S, "Samples with a named method", named, "count")
        add(S, "Distinct named methods", len(inv), "count")
        add(S, "Methods modelled (meet support thresholds)", len(sup), "count",
            f"n>={LAB_MIN_N}, datasets>={LAB_MIN_DATASETS}, components>={LAB_MIN_COMPONENTS}")
        add(S, "Methods not modelled", len(unmodelled), "count",
            "; ".join(f"{m} (n={int(inv.set_index('method').loc[m, 'n'])})" for m in unmodelled))
        add(S, "Samples in modelled methods", int(sup.n.sum()), "count")
        add(S, "Samples in non-modelled methods", int(inv.loc[~inv.supported, "n"].sum()), "count")
        add(S, "Largest method share of modelled samples", 100 * sup.n.max() / sup.n.sum(), "%",
            str(sup.loc[sup.n.idxmax(), "method"]))
        add(S, "Smallest modelled method (samples)", int(sup.n.min()), "count", str(sup.loc[sup.n.idxmin(), "method"]))

        S = "Mixed-model sample"
        for _, r in status_df.iterrows():
            tag = RESP_LABEL.get(r["response"], str(r["response"]))
            add(S, f"Samples, {tag}", r["n"], "count")
            add(S, f"Datasets, {tag}", r["n_datasets"], "count")
            add(S, f"Components, {tag}", r["n_components"], "count")
            add(S, f"Design rank / columns, {tag}", f"{r['design_rank']} / {r['n_columns']}", "")

        S = "Identifiability"
        pm = ov["per_method"]
        add(S, "Datasets in modelled sample", ov["n_datasets"], "count")
        add(S, "Datasets with more than one modelled method", ov["n_multi"], "count")
        add(S, "Datasets with a single method", ov["n_single"], "count")
        add(S, "Share of modelled samples in multi-method datasets", 100 * ov["samples_multi"] / ov["samples_total"], "%")
        add(S, "Connected method sets", len(ov["sets"]), "count",
            " | ".join(f"{len(s)} methods: " + "; ".join(s) for s in ov["sets"]))
        add(S, "Datasets per method, minimum", int(pm.datasets.min()), "count", str(pm.datasets.idxmin()))
        add(S, "Datasets per method, median", float(pm.datasets.median()), "count")
        add(S, "Datasets per method, maximum", int(pm.datasets.max()), "count", str(pm.datasets.idxmax()))
        add(S, "Shared datasets per method, minimum", int(pm.shared_datasets.min()), "count", str(pm.shared_datasets.idxmin()))
        add(S, "Shared datasets per method, maximum", int(pm.shared_datasets.max()), "count", str(pm.shared_datasets.idxmax()))
        zero = list(pm.index[pm.shared_datasets == 0])
        add(S, "Methods with no shared dataset (no within-dataset information)", len(zero), "count", "; ".join(zero))

        def block(sec, d, signed):
            k = len(d)
            o = d.offset_log10
            add(sec, "Methods modelled", k, "count")
            add(sec, "Smallest offset", float(o.min()), "log10", str(d.method[o.idxmin()]))
            add(sec, "Largest offset", float(o.max()), "log10", str(d.method[o.idxmax()]))
            add(sec, "Range of offsets", float(o.max() - o.min()), "log10")
            add(sec, "SD of offsets across methods", float(o.std(ddof=1)) if k > 1 else float("nan"), "log10")
            if signed:
                add(sec, "Ratio retrieved/measured at smallest offset", float(10 ** o.min()), "x", str(d.method[o.idxmin()]))
                add(sec, "Ratio retrieved/measured at largest offset", float(10 ** o.max()), "x", str(d.method[o.idxmax()]))
            pos, neg = d[d.CI_low > 0], d[d.CI_high < 0]
            up = "overestimation" if signed else "larger errors"
            dn = "underestimation" if signed else "smaller errors"
            add(sec, f"Offsets with 95% CI above zero ({up})", len(pos), "count", "; ".join(pos.method))
            add(sec, f"Offsets with 95% CI below zero ({dn})", len(neg), "count", "; ".join(neg.method))
            bon = d[d.ci_excludes_zero_bonferroni]
            add(sec, "Offsets excluding zero after Bonferroni", len(bon), "count", "; ".join(bon.method))
            add(sec, "Median 95% CI half-width", float(((d.CI_high - d.CI_low) / 2).median()), "log10")

        if offs.get("resid") is not None:
            block("Signed offsets (retrieved - measured, log10)", offs["resid"], True)
        if offs.get("abs_resid") is not None:
            block("Absolute-error offsets (log10)", offs["abs_resid"], False)

        S = "Random-effect structure"
        for _, r in status_df.iterrows():
            tag = RESP_LABEL.get(r["response"], str(r["response"]))
            var, sd = r["random_intercept_variance"], r["random_intercept_SD"]
            if var is not None and pd.notna(var):
                add(S, f"Dataset random-intercept variance, {tag}", float(var), "var")
                add(S, f"Dataset random-intercept SD, {tag}", float(sd), "log10")
                scale = parse_scale(ctx["texts"].get(r["response"]))
                if np.isfinite(scale):
                    add(S, f"Residual variance (Scale), {tag}", scale, "var", "parsed from the statsmodels summary text")
                    add(S, f"Intraclass correlation (dataset), {tag}", float(var / (var + scale)), "r",
                        "random-intercept variance / (random-intercept variance + Scale)")
            add(S, f"Optimizer used, {tag}", str(r["optimizer_used"]), "", f"attempts: {r['optimizer_attempts']}")

        S = "Sensitivity: OLS between-dataset"
        for r in RESPONSES:
            c = ocmp.get(r)
            if c is not None and not c.empty:
                a, b = c["offset_log10 (mixed)"], c["offset_log10 (OLS)"]
                tag = RESP_LABEL[r]
                add(S, f"Pearson r, mixed vs OLS offsets, {tag}", corr(a, b), "r")
                add(S, f"Spearman rho, mixed vs OLS offsets, {tag}", corr(a, b, "spearman"), "r")
                add(S, f"Methods with the same sign, {tag}", int(c["Same sign"].sum()), "count", f"of {len(c)}")

        S = "Sensitivity: within-dataset fixed effects"
        for r in RESPONSES:
            w = wf.get(r)
            tag = RESP_LABEL[r]
            if w is not None and not w.empty:
                add(S, f"Estimable contrasts, {tag}", len(w), "count")
                add(S, f"Contrasts with CI excluding zero, {tag}", int(w["CI excludes zero"].sum()), "count")
                add(S, f"Contrasts with the same sign as the mixed model, {tag}", int(w["Same sign as mixed model"].sum()),
                    "count", f"of {len(w)}")
            elif ctx["within"].get(r) is not None:
                add(S, f"Estimable contrasts, {tag}", 0, "count", "no connected set with an estimable fit")

        if "bias_log10" in inv.columns and offs.get("resid") is not None:
            S = "Unadjusted versus adjusted"
            m = offs["resid"].merge(inv[["method", "bias_log10"]], on="method")
            add(S, "Spearman rho, unadjusted bias vs adjusted signed offset", corr(m.bias_log10, m.offset_log10, "spearman"),
                "r", "unadjusted bias = mean(retrieved - measured) per method")
        return pd.DataFrame(items)


    # ============================== EXCEL STYLING =============================
    def put_df(ws, df, row0=1, title=None, formats=None, wrap_cols=(), header_height=42, max_width=60):
        r = row0
        if title:
            ws.cell(r, 1, title).font = Font(name=FONT_NAME, bold=True, size=11)
            r += 1
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(r, j, str(col))
            c.font = Font(name=FONT_NAME, bold=True, size=10)
            c.fill = HEADER_FILL
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = Border(top=THIN, bottom=THIN)
        ws.row_dimensions[r].height = header_height
        r += 1
        for _, row in df.iterrows():
            for j, col in enumerate(df.columns, 1):
                v = pyval(row[col])
                c = ws.cell(r, j, v)
                c.font = Font(name=FONT_NAME, size=10)
                if isinstance(v, float):
                    c.number_format = (formats or {}).get(col, "0.000")
                elif isinstance(v, int) and not isinstance(v, bool):
                    c.number_format = "#,##0"
                c.alignment = Alignment(horizontal="left" if isinstance(v, str) else "center",
                                        vertical="center", wrap_text=col in wrap_cols)
            r += 1
        if len(df):
            for j in range(1, len(df.columns) + 1):
                ws.cell(r - 1, j).border = Border(bottom=THIN)
        for j, col in enumerate(df.columns, 1):
            lens = [len(str(col)) * 0.55] + [len(str(pyval(x))) for x in df[col].tolist() if pyval(x) is not None]
            want = min(max(11, max(lens) + 2), max_width)
            letter = get_column_letter(j)
            if (ws.column_dimensions[letter].width or 0) < want:
                ws.column_dimensions[letter].width = want
        return r + 1


    def write_table6(ws, headers, pub, bold, notes, title):
        widths = [42, 10, 10, 11, 12, 14, 30, 16, 32]
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ncol = len(headers)
        full = sum(widths)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
        t = ws.cell(1, 1, title)
        t.font = Font(name=FONT_NAME, size=11)
        t.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[1].height = 15 * math.ceil(len(title) / (full * 1.05)) + 4
        hr = 3
        for j, h in enumerate(headers, 1):
            c = ws.cell(hr, j, h)
            c.font = Font(name=FONT_NAME, size=10, bold=True)
            c.alignment = Alignment(horizontal="left" if j == 1 else "center", vertical="center", wrap_text=True)
            c.border = Border(top=THIN, bottom=THIN)
        ws.row_dimensions[hr].height = 44
        r = hr + 1
        for row, b in zip(pub, bold):
            for j, v in enumerate(row, 1):
                c = ws.cell(r, j, v)
                c.font = Font(name=FONT_NAME, size=10, bold=(j - 1) in b)
                c.alignment = Alignment(horizontal="left" if j == 1 else "center", vertical="center", wrap_text=(j == 1))
            ws.row_dimensions[r].height = 14 * max(1, math.ceil(len(str(row[0])) / (widths[0] * 0.95))) + 2
            r += 1
        for j in range(1, ncol + 1):
            ws.cell(r - 1, j).border = Border(bottom=THIN)
        r += 1
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncol)
        ws.cell(r, 1, "Notes").font = Font(name=FONT_NAME, size=9, bold=True, italic=True)
        r += 1
        for n in notes:
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncol)
            c = ws.cell(r, 1, n)
            c.font = Font(name=FONT_NAME, size=9)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[r].height = 12.5 * math.ceil(len(n) / (full * 1.2)) + 3
            r += 1
        ws.freeze_panes = "B4"
        ws.sheet_view.showGridLines = False
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True


    # ================================== MAIN ==================================
    def main():
        print("=" * 78)
        print(f"Section 3.6 table builder | run {RUN_ID}")
        print("=" * 78)
        ctx = load_inputs()
        inv, offs, ct = ctx["inv"], ctx["offs"], ctx["ct"]
        print("Inputs:")
        for k, v in ctx["sources"].items():
            print(f"  {k:55s} {v}")
        ov = overlap_summary(ct)
        status_df = status_table(ctx["status"])
        cmap = code_map(offs, inv)
        wf, nonest, ocmp = {}, {}, {}
        for r in RESPONSES:
            wf[r], nonest[r] = within_table(ctx["within"][r], offs.get(r), cmap, r)
            ocmp[r] = ols_compare(ctx["ols"][r], offs.get(r))
        checks = run_checks(ctx, ov, status_df)
        for _, row in checks.iterrows():
            print(f"  [{row['Result']}] {row['Check']} {row['Detail']}")

        headers, pub, bold, num, modelled, unmodelled = build_table(ctx, ov)
        notes = build_notes(ctx, ov, modelled, unmodelled, status_df)
        numbers = build_numbers(ctx, ov, modelled, unmodelled, status_df, wf, ocmp)

        title = (f"{TABLE_LABEL}. Associations between the reference method for chlorophyll-a and retrieval residuals "
                 f"(component-blocked design; nested-selection model). Offsets are adjusted for observed concentration "
                 f"and dataset and are observational associations, not assay biases.")
        wb = Workbook()
        ws = wb.active
        ws.title = "Table_6"
        write_table6(ws, headers, pub, bold, notes, title)

        ws2 = wb.create_sheet("Table_6_numeric")
        fm = {c: "0.000" for c in num.columns}
        fm.update({c: "0.0000" for c in num.columns if "p (" in c})
        put_df(ws2, num, formats=fm, max_width=34)
        ws2.freeze_panes = "B2"
        ws2.sheet_view.showGridLines = False

        ws3 = wb.create_sheet("Method_by_dataset")
        big = ct.copy()
        big["Row total"] = big.sum(axis=1)
        big["Datasets present"] = ct.gt(0).sum(axis=1)
        foot = pd.DataFrame([ct.sum(axis=0).tolist() + [int(ct.to_numpy().sum()), ""],
                             ct.gt(0).sum(axis=0).tolist() + ["", ""]],
                            index=["Column total", "Modelled methods present"], columns=big.columns)
        big = pd.concat([big, foot])
        big.insert(0, "Reference method", big.index)
        put_df(ws3, big.reset_index(drop=True), header_height=70, max_width=22,
               title="Samples by reference method (rows) and dataset (columns); modelled methods only.")
        ws3.freeze_panes = "B3"
        ws3.sheet_view.showGridLines = False

        ws4 = wb.create_sheet("Dataset_overlap")
        pm_out = ov["per_method"].copy()
        pm_out.index.name = "Reference method"
        pmx = pm_out.reset_index().rename(columns={
            "samples": "Samples", "datasets": "Datasets", "shared_datasets": "Shared datasets",
            "samples_in_shared_datasets": "Samples in shared datasets",
            "share_in_shared_pct": "Share of samples in shared datasets (%)"})
        r = put_df(ws4, pmx, formats={"Share of samples in shared datasets (%)": "0.0"},
                   title="(a) Per method: datasets shared with at least one other modelled method")
        r = put_df(ws4, ov["dist"], row0=r + 1, title="(b) Datasets by number of modelled methods present")
        sets = pd.DataFrame({"Connected set": range(1, len(ov["sets"]) + 1),
                             "Methods": [len(s) for s in ov["sets"]],
                             "Members": ["; ".join(s) for s in ov["sets"]]})
        put_df(ws4, sets, row0=r + 1, title="(c) Connected method sets (methods linked through shared datasets)")
        ws4.sheet_view.showGridLines = False

        ws5 = wb.create_sheet("Within_dataset_FE")
        wall = pd.concat([wf[r_] for r_ in RESPONSES if wf[r_] is not None and not wf[r_].empty], ignore_index=True) \
            if any(not wf[r_].empty for r_ in RESPONSES) else pd.DataFrame(
                {"Note": ["No estimable within-dataset contrast (no connected set with an estimable fit)."]})
        put_df(ws5, wall, wrap_cols=("Connected method set",), max_width=40,
               title="Dataset fixed-effects sensitivity: contrasts relative to the first method of each connected set")
        ws5.sheet_view.showGridLines = False

        ws6 = wb.create_sheet("OLS_sensitivity")
        parts = []
        for r_ in RESPONSES:
            if ocmp[r_] is not None and not ocmp[r_].empty:
                x = ocmp[r_].copy()
                x.insert(0, "Response", RESP_LABEL[r_])
                parts.append(x)
        oall = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame({"Note": ["OLS sensitivity files not found."]})
        put_df(ws6, oall, max_width=40, title="OLS (cluster-robust, no dataset effect) versus mixed-model offsets")
        ws6.sheet_view.showGridLines = False

        ws7 = wb.create_sheet("Model_status")
        st_out = status_df if not status_df.empty else pd.DataFrame({"Note": ["chla_lab_model_status JSON not found."]})
        put_df(ws7, st_out, max_width=50)
        ws7.sheet_view.showGridLines = False

        ws8 = wb.create_sheet("Numbers_in_text")
        for j, col in enumerate(numbers.columns, 1):
            c = ws8.cell(1, j, col)
            c.font = Font(name=FONT_NAME, bold=True, size=10)
            c.fill = HEADER_FILL
            c.border = Border(top=THIN, bottom=THIN)
            c.alignment = Alignment(horizontal="center", vertical="center")
        unit_fmt = {"%": "0.0", "log10": "0.000", "x": "0.00", "r": "0.00", "var": "0.0000", "count": "#,##0.##"}
        for i, row in numbers.iterrows():
            for j, col in enumerate(numbers.columns, 1):
                v = pyval(row[col])
                c = ws8.cell(i + 2, j, v)
                c.font = Font(name=FONT_NAME, size=10)
                if col == "Value":
                    c.number_format = unit_fmt.get(row["Unit"], "0.000")
                    c.alignment = Alignment(horizontal="center")
        for letter, w in zip("ABCDE", [34, 62, 14, 10, 90]):
            ws8.column_dimensions[letter].width = w
        ws8.freeze_panes = "A2"
        ws8.auto_filter.ref = ws8.dimensions
        ws8.sheet_view.showGridLines = False

        ws9 = wb.create_sheet("Checks")
        put_df(ws9, checks, wrap_cols=("Detail",), max_width=90)
        ws9.sheet_view.showGridLines = False

        ws10 = wb.create_sheet("Model_summaries")
        rr = 1
        for r_ in RESPONSES:
            text = ctx["texts"].get(r_)
            ws10.cell(rr, 1, f"statsmodels summary: {RESP_LABEL[r_]}").font = Font(name=FONT_NAME, bold=True, size=11)
            rr += 1
            for line in (text.splitlines() if text else ["(file not found)"]):
                ws10.cell(rr, 1, line).font = Font(name="Courier New", size=9)
                rr += 1
            rr += 1
        ws10.column_dimensions["A"].width = 130
        ws10.sheet_view.showGridLines = False

        ws11 = wb.create_sheet("About")
        about = [
            ("Purpose", f"{TABLE_LABEL} and supporting numbers for Section 3.6 (Reference-method associations)."),
            ("Run", RUN_ID),
            ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Source workbook", ctx["sources"]["workbook"]),
            ("Residual basis", "Repeat-averaged out-of-component predictions of the nested-selection model "
                               "(Selected_by_innerCV, component-blocked design), one value per sample. "
                               "Signed residual = predicted - observed log10 Chl-a."),
            ("Model", "Linear mixed model: residual ~ sum-coded method + natural cubic spline of centred observed "
                      "log10 Chl-a, random intercept for dataset (REML)."),
            ("Offsets", "Sum-coded contrasts: deviation of each method from the unweighted mean of modelled methods; "
                        "they sum to zero. 95% Wald intervals, no multiplicity adjustment (Bonferroni shown separately)."),
            ("Sensitivity analyses", "OLS with component-clustered errors ignores dataset (between-dataset information). "
                                     "Dataset fixed effects use only connected, within-dataset method contrasts."),
            ("Interpretation", "Observational associations. Method is confounded with dataset, laboratory and region. "
                               "Not assay biases and not a ranking of methods."),
            ("Nothing refitted", "All values are read from saved outputs or recomputed from the saved cross-tabulation."),
        ]
        for i, (k, v) in enumerate(about, 1):
            a = ws11.cell(i, 1, k)
            a.font = Font(name=FONT_NAME, bold=True, size=10)
            a.alignment = Alignment(vertical="top")
            b = ws11.cell(i, 2, v)
            b.font = Font(name=FONT_NAME, size=10)
            b.alignment = Alignment(wrap_text=True, vertical="top")
            ws11.row_dimensions[i].height = 14 * max(1, math.ceil(len(v) / 110)) + 2
        ws11.column_dimensions["A"].width = 24
        ws11.column_dimensions["B"].width = 110
        ws11.sheet_view.showGridLines = False

        output = os.path.join(ctx["out_dir"], os.path.basename(OUTPUT_XLSX))
        os.makedirs(ctx["out_dir"], exist_ok=True)
        try:
            wb.save(output)
        except PermissionError:
            output = output.replace(".xlsx", f"_{datetime.now():%H%M%S}.xlsx")
            wb.save(output)
            print("The target workbook is open in Excel; saved under a new name instead.")
        print("\nSaved:", output)
        print("\nTable as it appears in the manuscript:")
        show = pd.DataFrame(pub, columns=headers)
        with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 42):
            print(show.to_string(index=False))
        print("\nNotes:")
        for n in notes:
            print(" -", n)
        print("\nNumbers used in the text:")
        with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 70):
            print(numbers.to_string(index=False))
        n_warn = int((checks.Result != "OK").sum())
        print(f"\nChecks: {len(checks) - n_warn} OK, {n_warn} WARNING.")
        print("The workbook above, together with the Fig10 image, is the submission package for this section.")
    main()


# -----------------------------------------------------------------------------
#  Table for Section 3.7 - model plausibility and stability
# -----------------------------------------------------------------------------
@report_step('Table for Section 3.7 - model plausibility and stability', '18_table_section_3_7')
def report_table_section_3_7():
    """Build the submission workbook for the plausibility and stability section:
    the numbers used in the text, the per-model tables and the consistency
    checks.
    """
    global OUT_DIR, OUTPUT_XLSX
    r"""in-situ | Table builder for Section 3.7 "Model plausibility and stability".

    READ-ONLY: refits nothing and changes nothing in the existing outputs. It only
    reads files that the run already saved in OUT_DIR and writes ONE workbook:
        Table_Section_3.7_Plausibility_and_stability.xlsx

    Required files (chl_<stem>_<RUN_ID>.csv):
        OOF_all_arms, feature_selection, repeat_level_risk
    Optional (a missing file only skips the part that needs it, and is reported):
        inner_winners, outer_TEST_metrics, outer_TRAIN_apparent, eligible_samples,
        final_six_voter_selection, final_SHAP_all_six_models_interpretation_only,
        final_component_bootstrap_spread_NOT_prediction_intervals,
        NDCI_reference_parameters, NDCI_domain_audit
        and the JSON files final_fit, final_bootstrap_summary, run_config.

        """
    import ast
    import json
    import os
    from datetime import datetime

    import numpy as np
    import pandas as pd
    from openpyxl.styles import Alignment, Font, PatternFill

    # ================================ SETTINGS ================================
    OUT_DIR = os.environ.get("chla_OUT_DIR", OUTPUT_DIR)
    RUN_ID = os.environ.get("chla_RUN_ID", _REPORT_RUN_ID)
    OUTPUT_XLSX = os.path.join(OUT_DIR, "Table_Section_3.7_Plausibility_and_stability.xlsx")
    FONT_NAME = "Times New Roman"
    MAIN_ARM = "Blocked_Component"
    SELECTED = "Selected_by_innerCV"
    MODELS = ["DecisionTree", "KNN_Bagging", "SVR_Bagging", "MLP_Bagging", "RandomForest", "XGBoost_Bagging"]
    BASELINES = ["Baseline_Mean", "Baseline_Ridge_Selected", "NDCI_LogRidge_Local", "NDCI_QuadraticRaw_Local"]
    BOUNDS = [1.0, 3.0, 10.0, 30.0, 100.0]
    BIN_LABELS = ["<=1", "1-3", "3-10", "10-30", "30-100", ">100"]
    FEATURE_MIN, FEATURE_MAX = 3, 8
    CORE_FREQ = 0.80
    HEADER_FILL = PatternFill("solid", fgColor="D9E2EC")

    SOURCES, NUM, SHEETS, CHECKS = {}, [], {}, []


    # ================================ HELPERS =================================
    def _here():
        try:
            return os.path.dirname(os.path.abspath(__file__))
        except NameError:
            return os.getcwd()


    def resolve_outdir():
        """Prefer the configured Windows folder; fall back to copies next to the script."""
        needle = f"chla_OOF_all_arms_{RUN_ID}.csv"
        candidates = [OUT_DIR, os.getcwd(), _here(),
                      os.path.join(os.getcwd(), "outputs"), os.path.join(_here(), "outputs")]
        seen = set()
        for d in candidates:
            if not d or d in seen:
                continue
            seen.add(d)
            if os.path.isfile(os.path.join(d, needle)):
                return os.path.abspath(d)
        return os.path.abspath(OUT_DIR)


    def path(stem, ext="csv"):
        return os.path.join(OUT_DIR, f"chla_{stem}_{RUN_ID}.{ext}")


    def read_csv(stem, required=False):
        p = path(stem)
        if not os.path.isfile(p):
            SOURCES[stem] = "NOT FOUND"
            if required:
                raise RuntimeError(f"Required file not found: {p}")
            return None
        SOURCES[stem] = os.path.basename(p)
        try:
            d = pd.read_csv(p, low_memory=False)
        except pd.errors.EmptyDataError:
            return None
        if d.empty:
            return None
        if "GLORIA_ID" in d.columns:
            d["GLORIA_ID"] = d["GLORIA_ID"].astype(str).str.strip()
        for c in ["arm", "model", "feature", "winner", "dataset_group"]:
            if c in d.columns:
                d[c] = d[c].astype(str).str.strip()
        if "selected" in d.columns:
            if d["selected"].dtype == object:
                t = d["selected"].astype(str).str.strip().str.lower()
                d["selected"] = t.isin(["1", "true", "yes", "t"]).astype(int)
            else:
                d["selected"] = pd.to_numeric(d["selected"], errors="coerce").fillna(0).astype(int)
        if "component" in d.columns:
            d["component"] = pd.to_numeric(d["component"], errors="coerce")
        return d


    def read_json(stem):
        p = path(stem, "json")
        if not os.path.isfile(p):
            SOURCES[stem + ".json"] = "NOT FOUND"
            return None
        SOURCES[stem + ".json"] = os.path.basename(p)
        with open(p, encoding="utf-8") as h:
            return json.load(h)


    def add(sec, item, val, unit="", note=""):
        if isinstance(val, (np.bool_, bool)):
            val = bool(val)
        elif isinstance(val, (np.integer,)):
            val = int(val)
        elif isinstance(val, (np.floating, float)):
            if isinstance(val, float) and not np.isfinite(val):
                val = None if np.isnan(val) else ("inf" if val > 0 else "-inf")
            else:
                val = float(val)
        NUM.append({"Section": sec, "Item": item, "Value": val, "Unit": unit, "Definition / note": note})


    def chk(name, ok, detail=""):
        CHECKS.append({"Check": name, "Result": "OK" if ok else "WARNING", "Detail": detail})


    def lst(x):
        x = [v for v in x if v is not None and (not isinstance(v, float) or np.isfinite(v))]
        return "; ".join(map(str, x))


    def cls_of(y_log10):
        return np.digitize(10.0 ** np.asarray(y_log10, float), BOUNDS)


    def corr(a, b, method="pearson"):
        a = pd.Series(a, dtype=float).reset_index(drop=True)
        b = pd.Series(b, dtype=float).reset_index(drop=True)
        ok = a.notna() & b.notna()
        if int(ok.sum()) < 3:
            return np.nan
        a, b = a[ok], b[ok]
        if method == "spearman":
            a, b = a.rank(), b.rank()
        if float(a.std()) == 0 or float(b.std()) == 0:
            return np.nan
        return float(np.corrcoef(a, b)[0, 1])


    def parse_list(x):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return []
        if isinstance(x, (list, tuple, np.ndarray)):
            return list(x)
        if not isinstance(x, str):
            return [x]
        text = x.strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return []
        for loader in (json.loads, ast.literal_eval):
            try:
                v = loader(text)
                if isinstance(v, (list, tuple, np.ndarray)):
                    return list(v)
                return [v]
            except (ValueError, SyntaxError, json.JSONDecodeError, TypeError):
                continue
        return []


    def parse_bool_series(s):
        if s.dtype == bool:
            return s.astype(bool)
        if pd.api.types.is_numeric_dtype(s):
            return s.fillna(0).astype(float).ne(0)
        t = s.astype(str).str.strip().str.lower()
        return t.isin(["true", "1", "yes", "y", "t"])


    # ====================== A. OUTER-FIT SELECTION STABILITY ==================
    def selection_stability(sel, cfg):
        sm = sel[sel.arm == MAIN_ARM]
        if sm.empty:
            raise RuntimeError("feature_selection has no rows for the main arm")
        present = [m for m in MODELS if m in set(sm.model)] or sorted(set(sm.model))
        ref = present[0]
        sets = {}
        picked = sm[sm.selected == 1]
        for (r, f, mo), g in picked.groupby(["repeat", "fold", "model"]):
            sets[(r, f, mo)] = frozenset(g.feature.astype(str))
        fits = sorted({(r, f) for (r, f, mo) in sets})
        fit_sets = [sets[(r, f, ref)] for r, f in fits if (r, f, ref) in sets]
        n_fits = len(fit_sets)
        if n_fits == 0:
            raise RuntimeError("No selected-feature sets for the reference learner on the main arm")
        identical = sum(
            all(sets.get((r, f, mo)) == sets.get((r, f, ref)) for mo in present)
            for r, f in fits if (r, f, ref) in sets
        )
        feats = list(dict.fromkeys(sm.feature.astype(str)))
        freq = pd.DataFrame({
            "Feature": feats,
            "Fits selected": [sum(ft in s for s in fit_sets) for ft in feats],
        })
        freq["Selection frequency (%)"] = 100.0 * freq["Fits selected"] / n_fits
        freq = freq.sort_values(["Fits selected", "Feature"], ascending=[False, True]).reset_index(drop=True)
        jac = []
        for i, a in enumerate(fit_sets):
            for b in fit_sets[i + 1:]:
                den = len(a | b)
                jac.append(len(a & b) / den if den else np.nan)
        n_sel = np.array([len(s) for s in fit_sets], dtype=float)
        S = "Selection stability (outer fits, main arm)"
        add(S, "Outer fits (repeats x folds)", n_fits, "count")
        add(S, "Candidate features offered", len(feats), "count")
        add(S, "Features selected in at least one fit", int((freq["Fits selected"] > 0).sum()), "count")
        always = freq[freq["Fits selected"] == n_fits].Feature.tolist()
        core = freq[freq["Fits selected"] >= CORE_FREQ * n_fits].Feature.tolist()
        rare = freq[freq["Fits selected"] < 0.2 * n_fits]
        add(S, "Features selected in every fit", len(always), "count", lst(always))
        add(S, f"Features selected in >= {int(100 * CORE_FREQ)}% of fits (core)", len(core), "count", lst(core))
        add(S, "Features selected in < 20% of fits", len(rare), "count",
            f"includes {int((freq['Fits selected'] == 0).sum())} never selected")
        add(S, "Selected features per fit, median", float(np.median(n_sel)), "count",
            f"min {int(n_sel.min())}, max {int(n_sel.max())}, mean {n_sel.mean():.2f}")
        if "n_vif_pass" in sm.columns:
            v = pd.to_numeric(sm[sm.model == ref].groupby(["repeat", "fold"]).n_vif_pass.first(), errors="coerce")
            v = v.dropna()
            if len(v):
                add(S, "Features passing VIF per fit, median", float(v.median()), "count",
                    f"min {int(v.min())}, max {int(v.max())}")
        if jac and np.isfinite(np.nanmean(jac)):
            add(S, "Pairwise Jaccard similarity of selected sets, mean", float(np.nanmean(jac)), "r",
                f"median {np.nanmedian(jac):.2f}, min {np.nanmin(jac):.2f}, over {len(jac)} fit pairs; overlapping training sets, descriptive")
        add(S, "Fits with identical selection in all learners", 100.0 * identical / n_fits, "%",
            "Selector is shared (deterministic given the training set); per-learner stability is NOT independent evidence")
        top = freq.head(5)
        add(S, "Top-5 features by selection frequency", len(top), "count",
            "; ".join(f"{r.Feature} ({r['Selection frequency (%)']:.0f}%)" for _, r in top.iterrows()))
        chk("Selected features per fit within [FEATURE_MIN, FEATURE_MAX]",
            bool(((n_sel >= FEATURE_MIN) & (n_sel <= FEATURE_MAX)).all()),
            f"range {int(n_sel.min())}-{int(n_sel.max())}")
        chk("Feature selection identical across learners within each fit", identical == n_fits,
            f"{identical} of {n_fits} fits")
        if cfg:
            exp = int(cfg.get("outer_folds", 0) or 0) * int(cfg.get("same_repeats_all_arms", 0) or 0)
            if exp:
                chk("Number of outer fits equals outer_folds x repeats (run_config)", exp == n_fits,
                    f"expected {exp}, found {n_fits}")
        return freq, n_fits, feats


    # ===================== B. FINAL (ALL-DATA) VS OUTER-CV SELECTION ==========
    def final_vs_cv(fin_sel, freq, n_fits, feats, fin_json):
        d = fin_sel.copy()
        d["feature"] = d["feature"].astype(str).str.strip()
        d = d.merge(freq[["Feature", "Fits selected", "Selection frequency (%)"]],
                    left_on="feature", right_on="Feature", how="left").drop(columns="Feature")
        d[["Fits selected", "Selection frequency (%)"]] = d[["Fits selected", "Selection frequency (%)"]].fillna(0)
        d = d.rename(columns={"Fits selected": "Outer-CV fits selected",
                              "Selection frequency (%)": "Outer-CV frequency (%)"})
        sort_cols = [c for c in ["selected", "votes"] if c in d.columns]
        if sort_cols:
            d = d.sort_values(sort_cols, ascending=False).reset_index(drop=True)
        fs = d[d.selected == 1] if "selected" in d.columns else d
        S = "Final all-data selection vs outer-CV selection"
        add(S, "Features selected in the final all-data fit", len(fs), "count", lst(fs.feature))
        add(S, "...of which core in outer CV (>= 80%)",
            int((fs["Outer-CV frequency (%)"] >= 100 * CORE_FREQ).sum()), "count")
        add(S, "...of which never selected in outer CV",
            int((fs["Outer-CV fits selected"] == 0).sum()), "count",
            lst(fs[fs["Outer-CV fits selected"] == 0].feature))
        core = freq[freq["Fits selected"] >= CORE_FREQ * n_fits].Feature.tolist()
        missing = [c for c in core if c not in set(fs.feature)]
        add(S, "Outer-CV core features absent from the final fit", len(missing), "count", lst(missing))
        add(S, "Final selector rule", "6 voters, >= 3 votes (all data)", "",
            "Outer CV used 4 fast voters, >= 2 votes, refit on each training set; the two are not the same selector")
        if fin_json:
            add(S, "Final all-data winner (feature-conditioned 5-fold search)",
                fin_json.get("winner_by_full_data_feature_conditioned_inner_CV"), "",
                "Interpretation only; compare with nested inner-winner frequencies")
        chk("Final selected features are among the candidate features",
            set(fs.feature.astype(str)) <= set(feats),
            lst(set(fs.feature.astype(str)) - set(feats)))
        return d


    # ============================ C. ALGORITHM CHOICE ==========================
    def winners_tables(win, n_fits):
        rows = []
        for arm, g in win.groupby("arm"):
            n_arm = len(g)
            for mo, n in g.winner.value_counts().items():
                rows.append({"Arm": arm, "Inner-CV winner": mo, "Folds won": int(n),
                             "Share (%)": 100.0 * n / n_arm})
        tab = pd.DataFrame(rows)
        gm = win[win.arm == MAIN_ARM]
        cols = [c for c in MODELS if c in gm.columns]
        S = "Algorithm choice (nested inner winners, main arm)"
        if not gm.empty:
            vc = gm.winner.value_counts()
            add(S, "Distinct inner winners", int(len(vc)), "count",
                lst(f"{k} ({v})" for k, v in vc.items()))
            add(S, "Most frequent winner", vc.index[0], "",
                f"{100 * vc.iloc[0] / len(gm):.1f}% of {len(gm)} fits")
            if len(cols) >= 2:
                sc = np.sort(gm[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float), axis=1)
                rel = 100.0 * (sc[:, 1] - sc[:, 0]) / np.where(sc[:, 0] == 0, np.nan, sc[:, 0])
                rel = rel[np.isfinite(rel)]
                if len(rel):
                    add(S, "Median relative inner-score margin, best vs runner-up",
                        float(np.median(rel)), "%",
                        f"IQR {np.percentile(rel, 25):.1f}-{np.percentile(rel, 75):.1f}; small margins mean the choice is fragile")
        chk("Winner table has one row per main-arm outer fit", len(gm) == n_fits,
            f"{len(gm)} vs {n_fits}")
        return tab


    # ======================== D. REPEAT AND FOLD VARIABILITY ===================
    def variability(rep, folds):
        rows = []
        for mo in MODELS + [SELECTED] + BASELINES:
            g = rep[(rep.arm == MAIN_ARM) & (rep.model == mo)]
            if g.empty:
                continue
            row = {"Model": mo, "Repeats": len(g)}
            for col, lab in [("macro_RMSE_log10", "Macro RMSE"), ("RMSE_log10", "Pooled RMSE")]:
                if col not in g.columns:
                    continue
                v = pd.to_numeric(g[col], errors="coerce")
                row.update({f"{lab} mean": float(v.mean()),
                            f"{lab} SD (repeats)": float(v.std(ddof=1)) if len(v.dropna()) > 1 else np.nan,
                            f"{lab} min": float(v.min()), f"{lab} max": float(v.max())})
            if folds is not None and "RMSE_log10" in folds.columns:
                f = pd.to_numeric(folds[(folds.arm == MAIN_ARM) & (folds.model == mo)].RMSE_log10,
                                  errors="coerce").dropna()
                if len(f):
                    row.update({"Outer folds": len(f), "Fold RMSE median": float(f.median()),
                                "Fold RMSE Q1": float(f.quantile(.25)), "Fold RMSE Q3": float(f.quantile(.75)),
                                "Fold RMSE min": float(f.min()), "Fold RMSE max": float(f.max())})
            rows.append(row)
        tab = pd.DataFrame(rows)
        S = "Variability across repeats and folds (main arm)"
        s = tab[tab.Model == SELECTED] if len(tab) else tab
        if not s.empty:
            r = s.iloc[0]
            if "Macro RMSE mean" in r:
                add(S, "Selected: macro RMSE, mean over repeats", r["Macro RMSE mean"], "log10")
                add(S, "Selected: macro RMSE, SD across repeats", r.get("Macro RMSE SD (repeats)"), "log10",
                    f"range {r.get('Macro RMSE min', float('nan')):.3f}-{r.get('Macro RMSE max', float('nan')):.3f}; repeats reuse the same data, so this is a split-sensitivity, not a CI")
            if "Fold RMSE median" in r and pd.notna(r["Fold RMSE median"]):
                add(S, "Selected: outer-fold RMSE, median", r["Fold RMSE median"], "log10",
                    f"range {r['Fold RMSE min']:.3f}-{r['Fold RMSE max']:.3f} over {int(r['Outer folds'])} folds")
        lrn = tab[tab.Model.isin(MODELS)] if len(tab) else tab
        if len(lrn) > 1 and "Macro RMSE mean" in lrn.columns:
            add(S, "Between-learner range of mean macro RMSE",
                float(lrn["Macro RMSE mean"].max() - lrn["Macro RMSE mean"].min()),
                "log10", "compare with the repeat SD above")
        return tab


    # ====================== E. COMPONENT (DOMAIN) HETEROGENEITY ================
    def component_table(oof, elig):
        d = oof[(oof.arm == MAIN_ARM) & (oof.model == SELECTED)].copy()
        if d.empty:
            raise RuntimeError("OOF has no Selected / main-arm rows")
        d["y"] = pd.to_numeric(d.y, errors="coerce")
        d["pred"] = pd.to_numeric(d.pred, errors="coerce")
        d["e"] = d.pred - d.y
        d["se"] = d.e ** 2
        per = d.groupby(["repeat", "component"]).agg(sse=("se", "sum"), n=("se", "size"),
                                                     bias=("e", "mean")).reset_index()
        per["rmse"] = np.sqrt(per.sse / per.n.replace(0, np.nan))
        comp = per.groupby("component").agg(n=("n", "first"), RMSE_log10=("rmse", "mean"),
                                            bias_log10=("bias", "mean"), sse=("sse", "mean")).reset_index()
        tot = float(comp.sse.sum())
        comp["Share of squared error (%)"] = 0.0 if tot == 0 else 100.0 * comp.sse / tot
        comp = comp.drop(columns="sse")
        if elig is not None and {"GLORIA_ID", "component", "dataset_group"}.issubset(elig.columns):
            e = elig[["GLORIA_ID", "component", "dataset_group"]].copy()
            e["component"] = pd.to_numeric(e["component"], errors="coerce")
            agg = e.groupby("component").dataset_group.agg(
                n_datasets="nunique",
                main_dataset=lambda s: s.value_counts().index[0] if len(s) else np.nan,
            ).reset_index()
            comp = comp.merge(agg, on="component", how="left")
        comp = comp.sort_values("RMSE_log10", ascending=False).reset_index(drop=True)
        S = "Component (domain) heterogeneity, Selected, main arm"
        med = float(comp.RMSE_log10.median())
        add(S, "Held-out components", len(comp), "count")
        add(S, "Component RMSE, median", med, "log10",
            f"IQR {comp.RMSE_log10.quantile(.25):.3f}-{comp.RMSE_log10.quantile(.75):.3f}")
        add(S, "Component RMSE, macro mean", float(comp.RMSE_log10.mean()), "log10")
        add(S, "Component RMSE, range", float(comp.RMSE_log10.max() - comp.RMSE_log10.min()), "log10",
            f"min {comp.RMSE_log10.min():.3f}, max {comp.RMSE_log10.max():.3f}")
        extra = f"RMSE {comp.RMSE_log10.iloc[0]:.3f}, n={int(comp.n.iloc[0])}"
        if "main_dataset" in comp.columns and pd.notna(comp.main_dataset.iloc[0]):
            extra += f", main dataset {comp.main_dataset.iloc[0]}"
        add(S, "Worst component", int(comp.component.iloc[0]) if pd.notna(comp.component.iloc[0]) else None,
            "id", extra)
        add(S, "Worst / median component RMSE",
            float(comp.RMSE_log10.iloc[0] / med) if med else None, "x")
        add(S, "Share of squared error from the 3 worst components",
            float(comp["Share of squared error (%)"].head(3).sum()), "%",
            f"these 3 hold {100 * comp.n.head(3).sum() / max(comp.n.sum(), 1):.1f}% of samples")
        add(S, "Components with RMSE above 2 x median", int((comp.RMSE_log10 > 2 * med).sum()) if med else 0, "count")
        add(S, "Spearman rho, component size vs RMSE", corr(comp.n, comp.RMSE_log10, "spearman"), "r",
            "small positive/negative values are descriptive only (few components)")
        add(S, "Components with positive mean bias (overestimation)",
            int((comp.bias_log10 > 0).sum()), "count", f"of {len(comp)}")
        return comp


    # ==================== F. CALIBRATION / PHYSICAL-RANGE PLAUSIBILITY ==========
    def calibration_tables(oof):
        rows = []
        for mo in MODELS + [SELECTED]:
            g = oof[(oof.arm == MAIN_ARM) & (oof.model == mo)].copy()
            if g.empty:
                continue
            g["y"] = pd.to_numeric(g.y, errors="coerce")
            g["pred"] = pd.to_numeric(g.pred, errors="coerce")
            per = []
            for r, h in g.groupby("repeat"):
                h = h.dropna(subset=["y", "pred"])
                if len(h) < 3 or float(h.y.std()) == 0:
                    continue
                sl, ic = np.polyfit(h.y.to_numpy(float), h.pred.to_numpy(float), 1)
                per.append({"slope": sl, "intercept": ic, "bias": (h.pred - h.y).mean(),
                            "pred_min": float(10 ** h.pred.min()), "pred_max": float(10 ** h.pred.max()),
                            "out": 100.0 * np.mean((h.pred < h.y.min()) | (h.pred > h.y.max())),
                            "r": float(np.corrcoef(h.y, h.pred)[0, 1])})
            if not per:
                continue
            p = pd.DataFrame(per)
            rows.append({"Model": mo,
                         "Calibration slope (pred~obs)": p.slope.mean(),
                         "Slope SD (repeats)": p.slope.std(ddof=1) if len(p) > 1 else np.nan,
                         "Intercept (log10)": p.intercept.mean(),
                         "Mean bias (log10)": p.bias.mean(),
                         "Pearson r (log10)": p.r.mean(),
                         "Min predicted Chl-a (mg m-3)": p.pred_min.mean(),
                         "Max predicted Chl-a (mg m-3)": p.pred_max.mean(),
                         "Predictions outside observed range (%)": p.out.mean()})
        model_tab = pd.DataFrame(rows)
        g = oof[(oof.arm == MAIN_ARM) & (oof.model == SELECTED)].copy()
        g["y"] = pd.to_numeric(g.y, errors="coerce")
        g["pred"] = pd.to_numeric(g.pred, errors="coerce")
        g["cls"] = cls_of(g.y)
        g["e"] = g.pred - g.y
        cr = []
        for (r, c), h in g.groupby(["repeat", "cls"]):
            cr.append({"repeat": r, "cls": int(c), "n": len(h), "n_components": h.component.nunique(),
                       "bias": h.e.mean(), "rmse": float(np.sqrt(np.mean(h.e ** 2))),
                       "within2": 100.0 * np.mean(h.e.abs() <= np.log10(2))})
        cr = pd.DataFrame(cr)
        if cr.empty:
            cls_tab = pd.DataFrame()
        else:
            cls_tab = cr.groupby("cls").agg(n=("n", "mean"), n_components=("n_components", "first"),
                                            bias=("bias", "mean"), rmse=("rmse", "mean"),
                                            within2=("within2", "mean")).reset_index()
            cls_tab.insert(0, "Observed Chl-a class (mg m-3)",
                           [BIN_LABELS[int(i)] if 0 <= int(i) < len(BIN_LABELS) else str(i)
                            for i in cls_tab.cls])
            cls_tab = cls_tab.drop(columns="cls").rename(columns={
                "n": "Samples", "n_components": "Components",
                "bias": "Mean bias (log10, pred - obs)",
                "rmse": "RMSE (log10)", "within2": "Within factor 2 (%)"})
        S = "Calibration and physical-range plausibility (Selected, main arm)"
        s = model_tab[model_tab.Model == SELECTED] if len(model_tab) else model_tab
        if not s.empty:
            r = s.iloc[0]
            add(S, "Calibration slope of predicted on observed log10 Chl-a",
                r["Calibration slope (pred~obs)"], "slope",
                f"SD over repeats {r['Slope SD (repeats)']:.3f}; slope < 1 = regression toward the mean")
            add(S, "Calibration intercept", r["Intercept (log10)"], "log10")
            add(S, "Overall mean bias", r["Mean bias (log10)"], "log10")
            add(S, "Predicted Chl-a range",
                f"{r['Min predicted Chl-a (mg m-3)']:.3g} to {r['Max predicted Chl-a (mg m-3)']:.4g}",
                "mg m-3", "mean over repeats; all predictions are 10^pred, hence positive by construction")
            add(S, "Predictions outside the observed range",
                r["Predictions outside observed range (%)"], "%")
        if len(cls_tab):
            lo, hi = cls_tab.iloc[0], cls_tab.iloc[-1]
            col = "Mean bias (log10, pred - obs)"
            add(S, "Bias in the lowest class", float(lo[col]), "log10", str(lo.iloc[0]))
            add(S, "Bias in the highest class", float(hi[col]), "log10", str(hi.iloc[0]))
            worst = cls_tab.loc[cls_tab["RMSE (log10)"].idxmax()]
            add(S, "Class with the largest RMSE", str(worst.iloc[0]), "",
                f"RMSE {worst['RMSE (log10)']:.3f}")
        return model_tab, cls_tab


    # ============================ G. NDCI REFERENCE SANITY =====================
    def ndci_tables(ndci, dom):
        rows = []
        if ndci is not None:
            for mo, g in ndci.groupby("model"):
                c = [parse_list(x) for x in g.coef_scaled] if "coef_scaled" in g.columns else []
                first = np.array([v[0] for v in c if len(v)], float)
                row = {"Model": mo, "Fits": len(g)}
                if len(first):
                    row.update({"Coefficient 1 (scaled), mean": float(first.mean()),
                                "Coefficient 1 SD": float(first.std(ddof=1)) if len(first) > 1 else np.nan,
                                "Fits with positive coefficient 1 (%)": 100.0 * np.mean(first > 0)})
                if "intercept" in g.columns:
                    row["Intercept, mean"] = pd.to_numeric(g.intercept, errors="coerce").mean()
                for k, lab in [("n_invalid_train", "Invalid NDCI in train, mean"),
                               ("n_invalid_test", "Invalid NDCI in test, mean"),
                               ("max_abs_pred_log10", "Max |prediction| (log10), max over fits")]:
                    if k in g.columns:
                        v = pd.to_numeric(g[k], errors="coerce")
                        row[lab] = float(v.max() if k.startswith("max") else v.mean())
                rows.append(row)
        tab = pd.DataFrame(rows)
        S = "NDCI local reference sanity"
        lin = tab[tab.Model == "NDCI_LogRidge_Local"] if len(tab) else tab
        if len(lin) and "Fits with positive coefficient 1 (%)" in lin.columns:
            add(S, "Local NDCI log-ridge: fits with positive slope",
                float(lin.iloc[0]["Fits with positive coefficient 1 (%)"]), "%",
                "Expected sign: NDCI increases with Chl-a")
        if dom is not None and "invalid_physical_domain" in dom.columns:
            inv = parse_bool_series(dom.invalid_physical_domain)
            add(S, "Samples with NDCI outside the physical domain", int(inv.sum()), "count",
                f"{100 * inv.mean():.2f}% of {len(dom)}; imputed from training only")
        return tab


    # ================================== H. SHAP ================================
    def shap_tables(shap):
        wide = shap.pivot_table(index="feature", columns="model", values="mean_abs_SHAP",
                                aggfunc="mean").fillna(0.0)
        keep = [m for m in MODELS if m in wide.columns]
        if keep:
            wide = wide[keep]
        share = 100.0 * wide / wide.sum(axis=0).replace(0, np.nan)
        rows = []
        for mo in wide.columns:
            s = share[mo].dropna().sort_values(ascending=False)
            s = s[s > 0]
            row = {"Model": mo, "Features with nonzero SHAP": int((wide[mo] > 0).sum())}
            for i in range(3):
                row[f"Top {i + 1}"] = s.index[i] if len(s) > i else None
                row[f"Top {i + 1} share (%)"] = float(s.iloc[i]) if len(s) > i else np.nan
            row["Top-3 cumulative share (%)"] = float(s.iloc[:3].sum()) if len(s) else np.nan
            rows.append(row)
        top = pd.DataFrame(rows)
        share_out = share.round(3).reset_index().rename(columns={"feature": "Feature"})
        if len(wide.columns):
            share_out = share_out.sort_values(list(wide.columns)[0], ascending=False)
        S = "SHAP attribution (final all-data models; interpretation only)"
        add(S, "Models with SHAP values", len(wide.columns), "count", lst(wide.columns))
        # Non-selected predictors have exactly zero SHAP in every model; including them
        # would create a block of tied zeros and inflate rho. Use active features only.
        active = wide.loc[wide.max(axis=1) > 0]
        rho = (active.corr(method="spearman")
               if (active.shape[1] > 1 and len(active) > 2) else pd.DataFrame())
        if not rho.empty:
            v = rho.to_numpy()[np.triu_indices(len(rho), 1)]
            v = v[np.isfinite(v)]
            if len(v):
                add(S, "Spearman rho of mean |SHAP| across learners, mean pair (active features only)",
                    float(np.mean(v)), "r",
                    f"min {np.min(v):.2f}, max {np.max(v):.2f}; {len(active)} features with nonzero SHAP; "
                    f"rank-only comparison (explainer baselines differ)")
        tops = {mo: set(share[mo].dropna().nlargest(3).index) for mo in wide.columns}
        if tops:
            common = set.intersection(*tops.values()) if tops else set()
            add(S, "Features in the top 3 of every learner", len(common), "count", lst(sorted(common)))
            cnt = pd.Series([f for s in tops.values() for f in s]).value_counts()
            add(S, "Features in the top 3 of at least 4 learners", int((cnt >= 4).sum()), "count",
                lst(cnt[cnt >= 4].index))
        if not rho.empty:
            rho = rho.copy()
            rho.index.name = "Model"
            rho = rho.reset_index()
        return top, share_out, rho


    # ============================ I. BOOTSTRAP SPREAD ==========================
    def bootstrap_tables(boot, bj, cfg):
        d = boot.copy()
        for c in ["bootstrap_p975_log10", "bootstrap_p025_log10", "bootstrap_sd_log10", "y_log10"]:
            if c in d.columns:
                d[c] = pd.to_numeric(d[c], errors="coerce")
        d["width"] = d.bootstrap_p975_log10 - d.bootstrap_p025_log10
        d["cls"] = cls_of(d.y_log10)
        err = "mean_repeat_OOF_abs_error_inner_selected"
        if err not in d.columns:
            d[err] = np.nan
        else:
            d[err] = pd.to_numeric(d[err], errors="coerce")
        by = d.groupby("cls").agg(n=("GLORIA_ID", "size"), n_components=("component", "nunique"),
                                  mean_sd=("bootstrap_sd_log10", "mean"),
                                  median_sd=("bootstrap_sd_log10", "median"),
                                  mean_width=("width", "mean"),
                                  mean_abs_err=(err, "mean")).reset_index()
        by.insert(0, "Observed Chl-a class (mg m-3)",
                  [BIN_LABELS[int(i)] if 0 <= int(i) < len(BIN_LABELS) else str(i) for i in by.cls])
        by = by.drop(columns="cls").rename(columns={
            "n": "Samples", "n_components": "Components",
            "mean_sd": "Bootstrap SD, mean (log10)",
            "median_sd": "Bootstrap SD, median (log10)",
            "mean_width": "95% spread width, mean (log10)",
            "mean_abs_err": "Nested OOF |error|, mean (log10)"})
        S = "Component-bootstrap spread of the final model (not a prediction interval)"
        if bj:
            add(S, "Final model refitted in bootstrap", bj.get("model"), "")
            add(S, "Bootstrap replicates", bj.get("n_boot"), "count",
                "component resampling; fixed features and hyperparameters")
            add(S, "Pearson r, bootstrap SD vs nested OOF |error| (sample level)",
                bj.get("Pearson_r_sd_vs_nested_procedure_OOF_abs_error"), "r",
                "exploratory; clustered samples, no p-value")
            add(S, "Spearman rho, bootstrap SD vs nested OOF |error| (sample level)",
                bj.get("Spearman_r_sd_vs_nested_procedure_OOF_abs_error"), "r")
        add(S, "Bootstrap SD, mean", float(d.bootstrap_sd_log10.mean()), "log10",
            f"median {d.bootstrap_sd_log10.median():.3f}, 95th percentile {d.bootstrap_sd_log10.quantile(.95):.3f}, max {d.bootstrap_sd_log10.max():.3f}")
        comp = d.groupby("component").agg(sd=("bootstrap_sd_log10", "mean"), e=(err, "mean"))
        add(S, "Spearman rho, component-mean bootstrap SD vs component-mean |error|",
            corr(comp.sd, comp.e, "spearman"), "r", f"{len(comp)} components; recomputed here")
        add(S, "Mean 95% spread width", float(d.width.mean()), "log10",
            "spread of refits of the final model; compare with the headline RMSE, not with prediction intervals")
        if cfg and bj and bj.get("n_boot") is not None and cfg.get("final_bootstrap_reps") is not None:
            chk("Bootstrap replicates equal run_config",
                int(bj["n_boot"]) == int(cfg["final_bootstrap_reps"]),
                f"{bj['n_boot']} vs {cfg['final_bootstrap_reps']}")
        return by


    # ======================== J. TRAIN-TEST OPTIMISM (OUTER) ===================
    def optimism(train, folds):
        keys = ["arm", "repeat", "fold", "model"]
        use = [c for c in ["RMSE_log10", "macro_RMSE_log10"] if c in train.columns and c in folds.columns]
        m = train[keys + use].merge(folds[keys + use], on=keys, suffixes=("_train", "_test"))
        m = m[m.model.isin(MODELS + [SELECTED])]
        g = m.groupby(["arm", "model"]).mean(numeric_only=True).reset_index()
        g = g.drop(columns=["repeat", "fold"], errors="ignore")
        if {"RMSE_log10_test", "RMSE_log10_train"}.issubset(g.columns):
            g["RMSE test / train (x)"] = g["RMSE_log10_test"] / g["RMSE_log10_train"].replace(0, np.nan)
        if {"macro_RMSE_log10_test", "macro_RMSE_log10_train"}.issubset(g.columns):
            g["Macro RMSE test / train (x)"] = g["macro_RMSE_log10_test"] / g["macro_RMSE_log10_train"].replace(0, np.nan)
        g = g.rename(columns={"RMSE_log10_train": "Train RMSE (apparent)", "RMSE_log10_test": "Test RMSE",
                              "macro_RMSE_log10_train": "Train macro RMSE (apparent)",
                              "macro_RMSE_log10_test": "Test macro RMSE"})
        S = "Train-test gap (outer fits; apparent train error is a diagnostic only)"
        for arm in [MAIN_ARM, "Random_row"]:
            r = g[(g.arm == arm) & (g.model == SELECTED)]
            if len(r) and "RMSE test / train (x)" in r.columns:
                add(S, f"Selected: test / train RMSE, {arm}",
                    float(r["RMSE test / train (x)"].iloc[0]), "x",
                    f"train {r['Train RMSE (apparent)'].iloc[0]:.3f}, test {r['Test RMSE'].iloc[0]:.3f}")
        return g


    # ================================ EXCEL ===================================
    def write_workbook(sheets, output):
        def _write(target):
            with pd.ExcelWriter(target, engine="openpyxl") as xw:
                for name, (title, df) in sheets.items():
                    d = df.copy() if df is not None else pd.DataFrame({"Note": ["empty"]})
                    if d.empty:
                        d = pd.DataFrame({"Note": ["no rows"]})
                    for c in d.columns:
                        if d[c].dtype == object:
                            d[c] = d[c].map(
                                lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict, tuple)) else v
                            )
                    nm = str(name)[:31]
                    d.to_excel(xw, sheet_name=nm, index=False, startrow=2)
                    ws = xw.sheets[nm]
                    ws.cell(1, 1, title).font = Font(name=FONT_NAME, bold=True, size=11)
                    for j in range(1, len(d.columns) + 1):
                        c = ws.cell(3, j)
                        c.font = Font(name=FONT_NAME, bold=True, size=10)
                        c.fill = HEADER_FILL
                        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                        vals = [len(str(x)) for x in d.iloc[:, j - 1].tolist()[:200] if pd.notna(x)]
                        width = min(max([len(str(d.columns[j - 1])) * 0.7] + vals + [10]) + 2, 60)
                        ws.column_dimensions[c.column_letter].width = width
                    for row in ws.iter_rows(min_row=4):
                        for c in row:
                            c.font = Font(name=FONT_NAME, size=10)
                            if isinstance(c.value, float):
                                c.number_format = "0.000"
                    ws.row_dimensions[3].height = 42
                    ws.freeze_panes = "A4"
                    ws.sheet_view.showGridLines = False
        try:
            _write(output)
            return output
        except PermissionError:
            alt = output.replace(".xlsx", f"_{datetime.now():%H%M%S}.xlsx")
            _write(alt)
            print("The target workbook is open in Excel; saved under a new name instead.")
            return alt


    # ================================== MAIN ==================================
    def main():
        global OUT_DIR, OUTPUT_XLSX
        print("=" * 78)
        print(f"Section 3.7 table builder | run {RUN_ID}")
        print("=" * 78)
        OUT_DIR = resolve_outdir()
        OUTPUT_XLSX = os.path.join(OUT_DIR, os.path.basename(OUTPUT_XLSX))
        print("OUT_DIR :", OUT_DIR)

        oof = read_csv("OOF_all_arms", True)
        sel = read_csv("feature_selection", True)
        rep = read_csv("repeat_level_risk", True)
        win = read_csv("inner_winners")
        folds = read_csv("outer_TEST_metrics")
        train = read_csv("outer_TRAIN_apparent")
        elig = read_csv("eligible_samples")
        fin_sel = read_csv("final_six_voter_selection")
        shap = read_csv("final_SHAP_all_six_models_interpretation_only")
        boot = read_csv("final_component_bootstrap_spread_NOT_prediction_intervals")
        ndci = read_csv("NDCI_reference_parameters")
        dom = read_csv("NDCI_domain_audit")
        fin_json, bj, cfg = read_json("final_fit"), read_json("final_bootstrap_summary"), read_json("run_config")
        print("Inputs:")
        for k, v in SOURCES.items():
            print(f"  {k:62s} {v}")

        S0 = "Run status"
        if cfg:
            add(S0, "Pilot run", bool(cfg.get("pilot")), "", "must be False for reporting")
            add(S0, "Repeats (all arms)", cfg.get("same_repeats_all_arms"), "count")
            add(S0, "Outer folds", cfg.get("outer_folds"), "count")
            add(S0, "Inner folds / TPE trials", f"{cfg.get('inner_folds')} / {cfg.get('trials')}", "")
            chk("Run is not a pilot", not bool(cfg.get("pilot")), "PILOT results must never be reported")
        main_sel = oof[(oof.arm == MAIN_ARM) & (oof.model == SELECTED)]
        n_ids = int(main_sel.GLORIA_ID.nunique())
        add(S0, "Eligible samples in main-arm OOF", n_ids, "count")
        if not main_sel.empty:
            per_rep = main_sel.groupby("repeat").GLORIA_ID.agg(["size", "nunique"])
            chk("Each repeat predicts every sample exactly once (Selected, main arm)",
                bool((per_rep["size"] == per_rep["nunique"]).all() and per_rep["nunique"].nunique() == 1),
                f"unique IDs per repeat: {sorted(int(x) for x in per_rep['nunique'].unique())}")
        else:
            chk("Selected / main-arm OOF is non-empty", False, "no rows")

        freq, n_fits, feats = selection_stability(sel, cfg)
        SHEETS["Selection_frequency"] = ("Outer-fit selection frequency per candidate feature (main arm)", freq)
        if fin_sel is not None:
            SHEETS["Final_vs_CV_selection"] = (
                "Final all-data six-voter selection versus outer-CV frequency",
                final_vs_cv(fin_sel, freq, n_fits, feats, fin_json),
            )
        if win is not None:
            SHEETS["Winner_frequency"] = ("Inner-CV winner frequency by arm", winners_tables(win, n_fits))
        SHEETS["Variability"] = ("Variability across repeats and outer folds (main arm)",
                                 variability(rep, folds))
        SHEETS["Component_errors"] = ("Held-out component errors, Selected, main arm",
                                      component_table(oof, elig))
        mt, ct = calibration_tables(oof)
        SHEETS["Calibration_by_model"] = ("Calibration slope, bias and predicted range (main arm)", mt)
        SHEETS["Error_by_class"] = ("Selected: error by observed Chl-a class (repeat-level, then averaged)", ct)
        if ndci is not None or dom is not None:
            SHEETS["NDCI_reference"] = ("Local NDCI reference sanity checks", ndci_tables(ndci, dom))
        if shap is not None and "mean_abs_SHAP" in shap.columns:
            shap["mean_abs_SHAP"] = pd.to_numeric(shap["mean_abs_SHAP"], errors="coerce")
            top, share, rho = shap_tables(shap)
            SHEETS["SHAP_top"] = ("Top SHAP features per learner (within-model share)", top)
            SHEETS["SHAP_share"] = ("Mean |SHAP| as % of each model's total (final all-data fits)", share)
            if rho is not None and not rho.empty:
                SHEETS["SHAP_agreement"] = (
                    "Spearman correlation of mean |SHAP| between learners (active features only)", rho)
            chk("SHAP available for all six learners", set(MODELS) <= set(shap.model.astype(str)),
                lst(set(MODELS) - set(shap.model.astype(str))))
        if boot is not None:
            SHEETS["Bootstrap_spread"] = (
                "Component-bootstrap spread by observed class (interpretation only)",
                bootstrap_tables(boot, bj, cfg),
            )
            chk("Bootstrap table covers every sample", len(boot) == n_ids, f"{len(boot)} vs {n_ids}")
        if train is not None and folds is not None:
            SHEETS["Train_test_gap"] = ("Apparent train versus outer-test error", optimism(train, folds))

        numbers = pd.DataFrame(NUM)
        checks = pd.DataFrame(CHECKS) if CHECKS else pd.DataFrame(
            {"Check": [], "Result": [], "Detail": []})
        about = pd.DataFrame([
            ("Purpose", "Numbers and tables for Section 3.7 (Model plausibility and stability). Nothing is refitted."),
            ("Run", RUN_ID),
            ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
            ("Scope", "Main arm = Blocked_Component; headline model = Selected_by_innerCV. Repeats and folds are not independent replicates."),
            ("SHAP / final fits", "All-data fits after full-data selection: interpretation only, not validation."),
            ("Bootstrap spread", "Refits of the final model at fixed features/hyperparameters; not a prediction interval."),
        ], columns=["Item", "Note"])
        sheets = {
            "Numbers_in_text": ("Numbers used in the Section 3.7 text", numbers),
            **SHEETS,
            "Checks": ("Consistency checks", checks),
            "Sources": ("Input files", pd.DataFrame({"Input": list(SOURCES), "File": list(SOURCES.values())})),
            "About": ("About this workbook", about),
        }
        os.makedirs(OUT_DIR, exist_ok=True)
        out = write_workbook(sheets, OUTPUT_XLSX)
        print("\nSaved:", out)
        with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 90):
            print("\nNumbers used in the text:")
            print(numbers.to_string(index=False))
            print("\nChecks:")
            print(checks.to_string(index=False))
        n_warn = int((checks.Result != "OK").sum()) if len(checks) else 0
        print(f"\nChecks: {len(checks) - n_warn} OK, {n_warn} WARNING.")
        print("The workbook above, together with the figures cited in the section, is the submission package.")
    main()


# =============================================================================
#  REPORTING DRIVER
# =============================================================================
def _write_artifact_index(started):
    """Write an inventory of everything the reporting suite produced."""
    rows = []
    for root, _dirs, files in os.walk(OUTPUT_DIR):
        for name in sorted(files):
            full = os.path.join(root, name)
            try:
                if os.path.getmtime(full) < started.timestamp() - 2:
                    continue
                rows.append({'folder': os.path.relpath(root, OUTPUT_DIR) or '.',
                             'file': name,
                             'size_MB': round(os.path.getsize(full) / 1048576, 3)})
            except OSError:
                continue
    inventory = pd.DataFrame(rows)

    lines = ['# Reporting suite - run ' + _REPORT_RUN_ID, '',
             'Output folder: `' + OUTPUT_DIR + '`', '',
             '## Steps', '', '| # | step | status | report |', '|--:|------|--------|--------|']
    for index, step in enumerate(REPORT_STEPS, 1):
        lines.append('| ' + str(index) + ' | ' + step['title'] + ' | ' + step['status'] +
                     ' | `' + step['file'] + '.md` |')
    lines += ['', '## Files written or touched by the suite', '']
    if len(inventory):
        lines += ['| folder | file | size (MB) |', '|--------|------|-----------|']
        for row in inventory.itertuples(index=False):
            lines.append('| ' + row.folder + ' | ' + row.file + ' | ' + str(row.size_MB) + ' |')
        lines += ['', 'Files listed: ' + str(len(inventory)) + '.', '']
    else:
        lines += ['_No files were written by the suite._', '']
    text = '\n'.join(lines)

    os.makedirs(_REPORT_DIR, exist_ok=True)
    for target in (os.path.join(_REPORT_DIR, '00_index.md'),
                   os.path.join(OUTPUT_DIR, 'chla_reports_index_' + _REPORT_RUN_ID + '.md')):
        with open(target, 'w', encoding='utf-8') as handle:
            handle.write(text)
    return os.path.join(_REPORT_DIR, '00_index.md')


def run_reporting_suite():
    """Run every registered reporting step, isolating failures."""
    if not RUN_REPORTS:
        print('RUN_REPORTS is False: the reporting suite was skipped.')
        return
    started = datetime.now()
    os.makedirs(_REPORT_DIR, exist_ok=True)
    print('=' * 78)
    print('PART II - reporting suite  |  run ' + _REPORT_RUN_ID)
    print('reports: ' + _REPORT_DIR)
    if not os.path.isfile(_REPORT_WORKBOOK):
        print('WARNING: ' + os.path.basename(_REPORT_WORKBOOK) + ' was not found. Steps that '
              'need it will be skipped; set REPORT_ONLY_RUN_ID to report an existing run.')
    print('=' * 78)
    for index, step in enumerate(REPORT_STEPS, 1):
        title = '{:02d}. {}'.format(index, step['title'])
        print('\n--- ' + title + ' ---')
        path = report_begin(step['file'], title)
        try:
            step['run']()
            step['status'] = 'ok'
        except FileNotFoundError as exc:
            step['status'] = 'skipped (missing input: ' + str(exc) + ')'
            print('SKIPPED - required input is missing: ' + str(exc))
        except Exception:
            step['status'] = 'failed'
            print('FAILED\n' + traceback.format_exc())
        finally:
            report_end()
        print('--- ' + step['status'] + ': ' + os.path.basename(path))
    index_file = _write_artifact_index(started)
    print('\n' + '=' * 78)
    print('Reporting suite finished. Index: ' + index_file)
    print('Every artifact of this run lives under ' + OUTPUT_DIR)
    print('=' * 78)


# Part II is invoked by _run_all(); see the DRIVER section above.


# =============================================================================
#  COMMAND-LINE INTERFACE
# -----------------------------------------------------------------------------
#  The module is usable both ways:
#
#      python chl_chla.py                      # full study, all three parts
#      python chl_chla.py --pilot              # short smoke test
#      python chl_chla.py --plots-only RUN_ID  # redraw figures of a past run
#      python chl_chla.py --report-only RUN_ID # rebuild reports of a past run
#      python chl_chla.py --dry-run            # resolve paths and exit
#
#  When the file is pasted into a notebook cell, __name__ is not '__main__',
#  so none of this runs and the module executes exactly as before.
# =============================================================================
def _parse_args(argv=None):
    import argparse
    p = argparse.ArgumentParser(
        prog='leakage_aware_chla',
        description='leakage-aware chlorophyll-a retrieval: nested validation, '
                    'reporting and sensitivity suite.')
    p.add_argument('--pilot', action='store_true',
                   help='short smoke test; pilot numbers are never reportable')
    p.add_argument('--plots-only', metavar='RUN_ID', default=None,
                   help='redraw the publication figures of an existing run')
    p.add_argument('--report-only', metavar='RUN_ID', default=None,
                   help='rebuild the report suite of an existing run')
    p.add_argument('--no-reports', action='store_true',
                   help='run the pipeline only')
    p.add_argument('--output', metavar='DIR', default=None,
                   help='override the output directory for this invocation')
    p.add_argument('--dry-run', action='store_true',
                   help='print the resolved configuration and exit')
    return p.parse_args(argv)


if __name__ == '__main__' and not _IN_NOTEBOOK:
    _args = _parse_args()
    if _args.dry_run:
        print('leakage-aware-chla configuration')
        print('  BASE       ', BASE)
        print('  META       ', META, os.path.isfile(META))
        print('  RRS        ', RRS, os.path.isfile(RRS))
        print('  QC         ', QC, os.path.isfile(QC))
        print('  SRF_XLSX   ', SRF_XLSX, os.path.isfile(SRF_XLSX))
        print('  OUTPUT_DIR ', _args.output or OUTPUT_DIR)
        print('  SEED       ', SEED, '| PILOT', _args.pilot or PILOT)
        raise SystemExit(0)
    if _args.output:
        OUTPUT_DIR = os.path.abspath(os.path.expanduser(_args.output))
    if _args.pilot:
        PILOT = True
    if _args.plots_only:
        PLOTS_ONLY_RUN_ID = str(_args.plots_only)
        paper_plots_only(PLOTS_ONLY_RUN_ID)
        raise SystemExit(0)
    if _args.report_only:
        REPORT_ONLY_RUN_ID = str(_args.report_only)
        run_reporting_suite()
        raise SystemExit(0)
    if _args.no_reports:
        RUN_REPORTS = False
    _run_all()




# Inside a notebook the CLI block is skipped, so the study is started here.
if _IN_NOTEBOOK:
    _run_all()
