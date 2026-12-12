"""
V&V code: leakage test, marker-gene label check, donor-split experiment and model swap.

Used by notebooks/02_vv.ipynb.
"""
import itertools
import time

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import log_loss, f1_score

import config as C
from src.model import (ece, risk_coverage, fit_temperature, fit_threshold, get_logits, dense)


### verification: leakage test ----------------------------------------------------------------

def fit_rules(adata, train_d, cal_d, n=C.N_TRAIN_BASELINE, seed=0):
    """
    Refit genes, scaler, model, temperature and threshold from training and calibration donors only.
    """

    trn = adata[adata.obs["donor_id"].isin(train_d)].copy()
    sc.pp.highly_variable_genes(trn, n_top_genes=C.N_HVG)
    g = trn.var_names[trn.var["highly_variable"]]
    sub = trn[:, g]
    if sub.n_obs > n:
        sub = sub[np.random.default_rng(seed).choice(sub.n_obs, n, replace=False)]
    sclr = StandardScaler(with_mean=False).fit(sub.X)
    m = LogisticRegression(**C.LR_PARAMS).fit(sclr.transform(sub.X), np.asarray(sub.obs["label4"].astype(str)))
    cal = adata[adata.obs["donor_id"].isin(cal_d)][:, g]
    yc = np.asarray(cal.obs["label4"].astype(str))
    zc = m.decision_function(sclr.transform(cal.X))
    T = fit_temperature(zc, yc, m.classes_)
    pc = softmax(zc / T, axis=1)
    return list(g), T, fit_threshold(pc.max(1), m.classes_[pc.argmax(1)] == yc)


### validation: marker-gene label check ---------------------------------------------------------------- 

def expr(adata, gene, name2id):
    return dense(adata[:, name2id[gene]].X)


def marker_share(adata, groups, markers, name2id):
    """
    Share of cells in each group with at least one count of each marker gene.
    """

    rows = []
    for mk in markers:
        if mk not in name2id:
            continue
        x = expr(adata, mk, name2id)
        rows.append({"marker": mk, **{g: round(float((x[m] > 0).mean()), 2) for g, m in groups.items()}})
    return pd.DataFrame(rows).set_index("marker")


def flag_suspect(four, y, name2id):
    """
    Label-suspect rule, marker genes only (no model input):
    labeled T cell, no CD3D and no CD3G counts, and KLRF1 or FCGR3A counts.
    """

    cd3d, cd3g, klrf1, fcgr3a = [expr(four, g, name2id) for g in ["CD3D", "CD3G", "KLRF1", "FCGR3A"]]
    return (y == "T cell") & (cd3d == 0) & (cd3g == 0) & ((klrf1 > 0) | (fcgr3a > 0))


def ambiguous_range(ts4, y, pred, suspect, name2id):
    """
    T-labeled cells that pass the rule but are still called NK. Each is placed by its 15 nearest
    TS neighbors (no model, no NYGC), and the TS error rate is reported as a range.
    """

    clean = ~suspect
    amb = clean & (y == "T cell") & (pred == "NK cell")
    cd3d, cd3g = expr(ts4, "CD3D", name2id), expr(ts4, "CD3G", name2id)
    ref_T = (y == "T cell") & (cd3d > 0) & (cd3g > 0) & ~amb
    ref_NK = y == "NK cell"
    use = (y == "T cell") | ref_NK
    tn = ts4[use].copy()
    sc.pp.highly_variable_genes(tn, n_top_genes=C.N_HVG)
    tn = tn[:, tn.var["highly_variable"]].copy()
    sc.pp.scale(tn, max_value=10)
    sc.tl.pca(tn, n_comps=30)
    Z = tn.obsm["X_pca"]
    grp = np.select([ref_T[use], ref_NK[use], suspect[use], amb[use]],
                    ["T (marker-confirmed)", "NK (TS label)", "label-suspect", "ambiguous"], default="other")
    cats = ["T (marker-confirmed)", "NK (TS label)", "label-suspect", "ambiguous", "other"]
    if (grp == "ambiguous").any():
        _, nbr = NearestNeighbors(n_neighbors=16).fit(Z).kneighbors(Z[grp == "ambiguous"])
        nbr_grp = grp[nbr[:, 1:]]
        share = pd.DataFrame({k: (nbr_grp == k).mean(1) for k in cats})
    else:                                   # can happen only in a tiny smoke-test subsample
        share = pd.DataFrame(columns=cats, dtype=float)
    nk_like = share["NK (TS label)"] + share["label-suspect"]
    verdict = np.where(nk_like > 0.6, "NK-like", np.where(share["T (marker-confirmed)"] > 0.6, "T-like", "mixed"))
    n_nk, n_t = int((verdict == "NK-like").sum()), int((verdict == "T-like").sum())

    w = pred != y
    n_err, n_cells, n_amb = int((w & clean).sum()), int(clean.sum()), int(amb.sum())
    rng_ = {"all ambiguous are NK": (n_err - n_amb) / (n_cells - n_amb),
            "by neighbors, low": (n_err - n_amb + n_t) / (n_cells - n_nk),
            "by neighbors, high": (n_err - n_nk) / (n_cells - n_nk),
            "all ambiguous are T": n_err / n_cells}
    calls = pd.Series(verdict).value_counts().to_dict()
    return amb, share, calls, rng_


### validation: donor splits and model swap ---------------------------------------------------------------- 

EVAL_SETS = [("", "NYGC test"), ("ts_", "TS (original)"), ("tsc_", "TS (clean)"),
             ("ok_", "OneK1K (original)"), ("okc_", "OneK1K (clean)")]

MODELS = {"LR": lambda: LogisticRegression(**C.LR_PARAMS),
          "RF": lambda: RandomForestClassifier(**C.RF_PARAMS),
          "MLP": lambda: MLPClassifier(**C.MLP_PARAMS)}


def run_split(D, ext, train_ds, test_ds, seed=0, n_train_cells=C.N_TRAIN_SPLIT, make_model=MODELS["LR"]):
    """
    Refit the whole pipeline on one donor split and evaluate it on every evaluation set.

    HVGs, scaler, model, temperature and threshold use only this split's training donors
    and the calibration donor. `ext` holds the external evaluation sets (see make_ext).
    """

    rng = np.random.default_rng(seed)
    tr_idx = np.where(np.isin(D.donor_arr, train_ds))[0]
    if len(tr_idx) > n_train_cells:                  # same number of training cells in every split
        tr_idx = rng.choice(tr_idx, n_train_cells, replace=False)
    c_idx = np.where(np.isin(D.donor_arr, D.cal_d))[0]
    te_idx = np.where(np.isin(D.donor_arr, test_ds))[0]

    tr_ad = D.ad[tr_idx].copy()
    sc.pp.highly_variable_genes(tr_ad, n_top_genes=C.N_HVG)
    g = tr_ad.var_names[tr_ad.var["highly_variable"]]
    sclr = StandardScaler(with_mean=False).fit(tr_ad[:, g].X)
    m = make_model().fit(sclr.transform(tr_ad[:, g].X), D.label_arr[tr_idx])
    cls = m.classes_

    yc = D.label_arr[c_idx]
    zc = get_logits(m, sclr.transform(D.ad[c_idx][:, g].X))
    T = fit_temperature(zc, yc, cls)
    pcc = softmax(zc / T, axis=1)
    thr = fit_threshold(pcc.max(1), cls[pcc.argmax(1)] == yc)

    def evaluate(X, y, prefix):
        z = get_logits(m, sclr.transform(X))
        pr, pc = softmax(z, axis=1), softmax(z / T, axis=1)
        pred = cls[pr.argmax(1)]
        corr = cls[pc.argmax(1)] == y
        acc = pc.max(1) >= thr
        return {f"{prefix}accuracy": (pred == y).mean(),
                f"{prefix}macro_f1": f1_score(y, pred, average="macro"),
                f"{prefix}ECE_raw": ece(pr, y, cls), f"{prefix}ECE_cal": ece(pc, y, cls),
                f"{prefix}NLL_raw": log_loss(y, pr, labels=cls),
                f"{prefix}NLL_cal": log_loss(y, pc, labels=cls),
                f"{prefix}coverage": acc.mean(),
                f"{prefix}risk_abstain": (~corr[acc]).mean() if acc.any() else np.nan,
                f"{prefix}risk_target_met": bool((~corr[acc]).mean() <= C.TARGET_RISK) if acc.any() else False,
                f"{prefix}errors_total": int((~corr).sum()),
                f"{prefix}errors_removed": int((~corr & ~acc).sum())}

    out = {"n_train": len(train_ds), "train": ",".join(map(str, train_ds)),
           "test": ",".join(map(str, test_ds)), "T": T, "threshold": thr}
    out.update(evaluate(D.ad[te_idx][:, g].X, D.label_arr[te_idx], ""))
    for prefix, (adata, y) in ext["sets"].items():
        out.update(evaluate(adata[:, g].X, y, prefix))

    # cell types never seen in training: share given a confident label anyway
    for prefix, other in ext["other"].items():
        p_o = softmax(get_logits(m, sclr.transform(other[:, g].X)) / T, axis=1)
        out[f"{prefix}other_labeled"] = (p_o.max(1) >= thr).mean()
    return out


def make_ext(D, ts_clean_mask, ok_clean_mask):
    """
    External evaluation sets used in every split: original labels and label-suspect cells removed.
    """

    return {"sets": {"ts_": (D.ts4, D.y_ts),
                     "tsc_": (D.ts4[ts_clean_mask].copy(), D.y_ts[ts_clean_mask]),
                     "ok_": (D.ok4, D.y_ok),
                     "okc_": (D.ok4[ok_clean_mask].copy(), D.y_ok[ok_clean_mask])},
            "other": {"ts_": D.ts_other, "ok_": D.ok_other}}


def donor_pool(D):
    """
    The 7 donors other than the calibration donor.
    """

    return [d for d in sorted(D.ad.obs["donor_id"].unique()) if d not in list(D.cal_d)]


def add_derived(df):
    for p, _ in EVAL_SETS:
        df[f"{p}error"] = 1 - df[f"{p}accuracy"]
        df[f"{p}dECE"] = df[f"{p}ECE_cal"] - df[f"{p}ECE_raw"]
    return df


def run_experiment(D, ext, model="LR"):
    """
    Every combination of 5, 4, 3, 2 and 1 training donors from the pool (119 splits).
    """

    pool, rows, t0 = donor_pool(D), [], time.time()
    for k in C.KS:
        combos = list(itertools.combinations(pool, k))[:C.MAX_SPLITS]
        for i, trd in enumerate(combos):
            o = run_split(D, ext, list(trd), [d for d in pool if d not in trd], seed=i, make_model=MODELS[model])
            o["model"] = model
            rows.append(o)
        print(f"{model} train {k}: {len(combos)} splits done ({time.time() - t0:.0f} sec)")
    return add_derived(pd.DataFrame(rows))
