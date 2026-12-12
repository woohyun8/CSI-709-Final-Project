"""
Model code: data loading, label mapping, preprocessing, classifier, temperature scaling, abstention.

Used by notebooks/01_model.ipynb and notebooks/02_vv.ipynb.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad_
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

import config as C

### labels ---------------------------------------------------------------- 
# Cell Ontology ID -> 4 classes. The same map is used for all three datasets.
# Types that cannot be matched reliably across datasets (NKT, MAIT, gamma-delta T,
# dendritic cells, plasma cells) are left out.

ONTOLOGY_MAP = {
    # B cells
    "CL:0000236": "B cell", "CL:0000788": "B cell", "CL:0000787": "B cell",
    # NK cells
    "CL:0000623": "NK cell", "CL:0000938": "NK cell",
    # Monocytes
    "CL:0001054": "Monocyte", "CL:0002396": "Monocyte", "CL:0000576": "Monocyte",
    "CL:0000860": "Monocyte", "CL:0002393": "Monocyte", "CL:0000875": "Monocyte",
    # T cells
    "CL:0000624": "T cell", "CL:0000625": "T cell", "CL:0000895": "T cell",
    "CL:0000900": "T cell", "CL:0000904": "T cell", "CL:0000905": "T cell",
    "CL:0000907": "T cell", "CL:0000913": "T cell", "CL:0000934": "T cell",
    "CL:0000815": "T cell", "CL:0002677": "T cell", "CL:0002678": "T cell",
}


def is_int(M):
    """
    True if the first rows of a matrix hold integer counts.
    """

    d = M[:500].data if hasattr(M, "data") else np.asarray(M[:500]).ravel()
    return np.allclose(d % 1, 0)


def dense(x):
    return x.toarray().ravel() if hasattr(x, "toarray") else np.asarray(x).ravel()


### data ---------------------------------------------------------------- 

def load_data():
    """
    Read the three datasets and add the 4-class label column `label4`.
    """

    nygc = sc.read_h5ad(C.NYGC_PATH)
    ts = sc.read_h5ad(C.TS_PATH)
    ts = ts[ts.obs["assay"] == C.TS_ASSAY].copy()
    onek = ad_.read_h5ad(C.ONEK_PATH)

    if C.SMOKE:   # small random subsample with the same structure
        rng = np.random.default_rng(0)
        n = C.SMOKE_CELLS
        donor = nygc.obs["donor_id"].values
        keep = np.concatenate([rng.choice(np.where(donor == d)[0], min(n["nygc_per_donor"], (donor == d).sum()),
                                          replace=False) for d in nygc.obs["donor_id"].unique()])
        nygc = nygc[np.sort(keep)].copy()
        ts = ts[np.sort(rng.choice(ts.n_obs, min(n["ts"], ts.n_obs), replace=False))].copy()
        onek = onek[np.sort(rng.choice(onek.n_obs, min(n["onek"], onek.n_obs), replace=False))].copy()

    for a in (nygc, ts, onek):
        a.obs["label4"] = a.obs["cell_type_ontology_term_id"].astype(str).map(ONTOLOGY_MAP)
    return nygc, ts, onek


def normalize(a):
    """
    Per-cell step only: scale each cell to 10,000 counts, then log(1 + x).
    """

    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    return a


def prep_external(counts, shared):
    """
    External data: shared genes and per-cell normalization. Nothing is fit on these data.
    """

    a = normalize(counts[:, shared].copy())
    four = a[a.obs["label4"].notna()].copy()
    other = a[a.obs["label4"].isna()].copy()
    return a, four, other, np.asarray(four.obs["label4"].astype(str))


def prepare(nygc, ts, onek):
    """
    Shared genes, NYGC preprocessing, baseline donor split, HVGs and external preprocessing.

    Returns one object D that holds everything the model and the V&V code need.
    """

    ts_counts = ts.raw.to_adata()               # TS: raw counts are in .raw (X is normalized)
    ts_counts.obs = ts.obs.copy()
    nygc_genes = nygc.raw.var_names if nygc.raw is not None else nygc.var_names
    shared = nygc_genes.intersection(ts_counts.var_names).intersection(onek.var_names)   # NYGC order

    ad = nygc[nygc.obs["label4"].notna()].copy()
    if ad.raw is not None:
        ad = ad.raw.to_adata()                  # raw counts, obs kept
    ad = normalize(ad[:, shared].copy())

    # baseline donor split: 5 training, 1 calibration, 2 test donors
    donors = sorted(ad.obs["donor_id"].unique())
    rng = np.random.default_rng(C.SPLIT_SEED)
    rng.shuffle(donors)
    train_d, cal_d, test_d = donors[:5], donors[5:6], donors[6:]

    tr = ad[ad.obs["donor_id"].isin(train_d)].copy()
    sc.pp.highly_variable_genes(tr, n_top_genes=C.N_HVG)     # genes chosen from training donors only
    genes = tr.var_names[tr.var["highly_variable"]]

    ts_all, ts4, ts_other, y_ts = prep_external(ts_counts, shared)
    ok_all, ok4, ok_other, y_ok = prep_external(onek, shared)

    sym = (ts_all.var["feature_name"].astype(str).values
           if "feature_name" in ts_all.var.columns else ts_all.var_names.astype(str).values)

    return SimpleNamespace(
        nygc=nygc, ts_counts=ts_counts, shared=shared, ad=ad,
        train_d=train_d, cal_d=cal_d, test_d=test_d, hvg_train=tr.var_names, genes=genes,
        donor_arr=np.asarray(ad.obs["donor_id"].astype(str)),
        label_arr=np.asarray(ad.obs["label4"].astype(str)),
        ts_all=ts_all, ts4=ts4, ts_other=ts_other, y_ts=y_ts,
        ok_all=ok_all, ok4=ok4, ok_other=ok_other, y_ok=y_ok,
        name2id=dict(zip(sym, ts_all.var_names)),
    )


### confidence, metrics ---------------------------------------------------------------- 

def ece(p, y, classes, bins=15):
    """
    Expected calibration error: weighted gap between confidence and accuracy per bin.
    """

    conf, correct = p.max(1), classes[p.argmax(1)] == y
    edges, total = np.linspace(0, 1, bins + 1), 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def brier(p, y, classes):
    """
    Multiclass Brier score
    """

    onehot = (y[:, None] == classes[None, :]).astype(float)
    return ((p - onehot) ** 2).sum(1).mean()


def unc_scores(p):
    """
    Three confidence scores; higher = more confident
    """

    s = np.sort(p, axis=1)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    return {"max_prob": s[:, -1], "margin": s[:, -1] - s[:, -2], "neg_entropy": -ent}


def risk_coverage(score, correct):
    """
    Sort cells from most to least confident; risk = error rate among accepted cells
    """

    order = np.argsort(-score)
    err = (~correct[order]).astype(float)
    n = np.arange(1, len(err) + 1)
    return n / len(err), np.cumsum(err) / n, score[order]


### calibration, abstention ---------------------------------------------------------------- 

def get_logits(m, X):
    """
    LR gives decision scores; RF and MLP only give probabilities, so log(prob) is used.
    """

    if hasattr(m, "decision_function"):
        return m.decision_function(X)
    return np.log(np.clip(m.predict_proba(X), 1e-12, 1))


def fit_temperature(z, y, classes):
    """
    Temperature T that minimizes the negative log-likelihood on the calibration donor.
    """
    
    return minimize_scalar(lambda t: log_loss(y, softmax(z / t, axis=1), labels=classes),
                           bounds=C.T_BOUNDS, method="bounded").x


def fit_threshold(score, correct, target=C.TARGET_RISK):
    """
    Lowest confidence threshold at which the error among accepted calibration cells is <= target.
    """

    _, risk, sorted_score = risk_coverage(score, correct)
    ok = np.where(risk <= target)[0]
    return sorted_score[ok.max()] if ok.size else np.inf


def fit_baseline(D):
    """
    Baseline model: logistic regression on 5 donors, T and thresholds on the calibration donor.
    """
    
    def get_xy(donor_list, n=None, seed=0):
        sub = D.ad[D.ad.obs["donor_id"].isin(donor_list), D.genes]
        if n and sub.n_obs > n:
            sub = sub[np.random.default_rng(seed).choice(sub.n_obs, n, replace=False)]
        return sub.X, np.asarray(sub.obs["label4"].astype(str))

    Xtr, ytr = get_xy(D.train_d, n=C.N_TRAIN_BASELINE)
    Xc, yc = get_xy(D.cal_d)
    Xte, yte = get_xy(D.test_d)

    scaler = StandardScaler(with_mean=False).fit(Xtr)          # fit on training data only
    Xtr, Xc, Xte = scaler.transform(Xtr), scaler.transform(Xc), scaler.transform(Xte)
    clf = LogisticRegression(**C.LR_PARAMS).fit(Xtr, ytr)
    classes = clf.classes_

    z_c, z_te = clf.decision_function(Xc), clf.decision_function(Xte)
    T = fit_temperature(z_c, yc, classes)                       # calibration donor only
    p_c, p_raw, p_cal = softmax(z_c / T, axis=1), softmax(z_te, axis=1), softmax(z_te / T, axis=1)
    corr_c, corr_te = classes[p_c.argmax(1)] == yc, classes[p_cal.argmax(1)] == yte

    rows = []
    for name in ["max_prob", "margin", "neg_entropy"]:
        s_c, s_te = unc_scores(p_c)[name], unc_scores(p_cal)[name]
        thr = fit_threshold(s_c, corr_c)                        # calibration donor only
        acc = s_te >= thr
        rows.append({"score": name, "threshold": thr,
                     "cal_coverage": (s_c >= thr).mean(), "test_coverage": acc.mean(),
                     "test_risk": (~corr_te[acc]).mean() if acc.any() else np.nan,
                     "errors_kept": int((~corr_te[acc]).sum()),
                     "errors_abstained": int((~corr_te[~acc]).sum()),
                     "AURC": risk_coverage(s_te, corr_te)[1].mean()})
    abst = pd.DataFrame(rows)
    thresholds = dict(zip(abst["score"], abst["threshold"]))

    return SimpleNamespace(scaler=scaler, clf=clf, classes=classes, T=T,
                           thresholds=thresholds, thr=thresholds["max_prob"], abst_table=abst,
                           Xtr=Xtr, ytr=ytr, Xc=Xc, yc=yc, Xte=Xte, yte=yte,
                           z_c=z_c, z_te=z_te, p_c=p_c, p_raw=p_raw, p_cal=p_cal,
                           corr_c=corr_c, corr_te=corr_te)


def predict(B, adata, genes):
    """
    Apply the fitted baseline model to new cells. Returns calibrated probabilities.
    """

    z = B.clf.decision_function(B.scaler.transform(adata[:, genes].X))
    return softmax(z / B.T, axis=1), z
