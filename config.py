"""
Settings for the whole project. Change the run mode here; everything else stays fixed.

All values below were chosen before looking at the external results.
"""
from pathlib import Path

### run mode ---------------------------------------------------------------- 

SMOKE = False   # True: quick check on a small random subsample (about 4 min), writes to results_smoke/
RERUN = True    # False: load the saved CSVs of the two long experiments instead of rerunning them

### paths (relative to this file) ---------------------------------------------------------------- 

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
NYGC_PATH = DATA / "raw" / "nygc_multimodal_pbmc.h5ad"
TS_PATH = DATA / "raw" / "tabula_sapiens_blood.h5ad"
ONEK_PATH = DATA / "onek1k_50donors.h5ad"
OUT = ROOT / ("results_smoke" if SMOKE else "results")
OUT.mkdir(exist_ok=True)

### model settings ---------------------------------------------------------------- 

TARGET_RISK = 0.0005        # abstention target: at most 0.05% wrong among labeled cells
N_HVG = 2000                # highly variable genes, chosen on training donors only
N_TRAIN_BASELINE = 40000    # training cells for the baseline model
N_TRAIN_SPLIT = 20000       # training cells per donor split (same for every split)
T_BOUNDS = (0.05, 10)       # search range for the temperature T
SPLIT_SEED = 0              # seed for the baseline donor split
TS_ASSAY = "10x 3' v3"      # Tabula Sapiens cells used (same chemistry as NYGC)

### V&V settings ---------------------------------------------------------------- 
KS = [5, 4, 3, 2, 1]                  # numbers of training donors in the donor-split experiment
MAX_SPLITS = 2 if SMOKE else None     # smoke test: only 2 donor combinations per training size
SMOKE_CELLS = {"nygc_per_donor": 600, "ts": 6000, "onek": 6000}

# Classifiers compared in the model swap (logistic regression is the main model)

RF_PARAMS = dict(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0)
MLP_PARAMS = dict(hidden_layer_sizes=(128,), early_stopping=True, max_iter=50, random_state=0)
LR_PARAMS = dict(max_iter=1000)
