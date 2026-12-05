from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from .classifiers import make_feature_scaler, make_fixed_classifiers
from .data import cv_folds
from .metrics import clopper_pearson, macro_metrics
from .mrmr import mrmr_rank


def fuse(f_gray: np.ndarray, f_rgb: np.ndarray) -> np.ndarray:
    """Feature-level concatenation, Eq. (13)."""
    return np.concatenate([f_gray, f_rgb], axis=1)


def _fit_predict(clf, scaler, X_tr, y_tr, X_te):
    sc = clone(scaler).fit(X_tr)
    model = clone(clf).fit(sc.transform(X_tr), y_tr)
    return model.predict(sc.transform(X_te))


def _row(setting, k, clf_name, y_true, y_pred, n_gray=None, n_rgb=None):
    m = macro_metrics(y_true, y_pred)
    correct = int((np.asarray(y_true) == np.asarray(y_pred)).sum())
    lo, hi = clopper_pearson(correct, len(y_true))
    return {"features": setting, "k": k, "classifier": clf_name, "n_gray": n_gray, "n_rgb": n_rgb,
            "accuracy": m["accuracy"], "precision_macro": m["precision"], "sensitivity_macro": m["sensitivity"],
            "specificity_macro": m["specificity"], "f1_macro": m["f1"], "n_test": len(y_true),
            "n_correct": correct, "acc_ci95_low": lo, "acc_ci95_high": hi}


def run_holdout(f_gray, f_rgb, y, train_idx, test_idx, cfg) -> pd.DataFrame:
    """Tables 4 and 5: before and after mRMR selection on the 80:20 split."""
    clfs = make_fixed_classifiers(cfg)
    scaler = make_feature_scaler(cfg["downstream"]["feature_scaler"])
    d_gray = f_gray.shape[1]
    rows = []
    sets = {"grayscale": f_gray, "rgb": f_rgb, "fused": fuse(f_gray, f_rgb)}
    for name, F in sets.items():
        for cn, clf in clfs.items():
            pred = _fit_predict(clf, scaler, F[train_idx], y[train_idx], F[test_idx])
            rows.append(_row(name, None, cn, y[test_idx], pred))
    F = sets["fused"]
    k_values = cfg["downstream"]["k_values"]
    ranking = mrmr_rank(F[train_idx], y[train_idx], max(k_values), cfg["mrmr"]["n_bins"])
    for k in k_values:
        sel = ranking[:k]
        n_gray = int((sel < d_gray).sum())
        for cn, clf in clfs.items():
            pred = _fit_predict(clf, scaler, F[train_idx][:, sel], y[train_idx], F[test_idx][:, sel])
            rows.append(_row("fused+mRMR", k, cn, y[test_idx], pred, n_gray, len(sel) - n_gray))
    return pd.DataFrame(rows)


def run_cv(f_gray, f_rgb, y, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 6: downstream 5-fold CV; scaling and mRMR refitted inside each training fold.

    Returns (summary of fold means, fold-level rows).

    Note: the Swin streams are reused, so this cross-validates the downstream stage only.
    """
    clfs = make_fixed_classifiers(cfg)
    scaler = make_feature_scaler(cfg["downstream"]["feature_scaler"])
    F = fuse(f_gray, f_rgb)
    d_gray = f_gray.shape[1]
    k_values = cfg["downstream"]["k_values"]
    fold_rows = []
    for fold, (tr, te) in enumerate(cv_folds(y, cfg["downstream"]["cv_folds"], cfg["downstream"]["cv_random_state"])):
        ranking = mrmr_rank(F[tr], y[tr], max(k_values), cfg["mrmr"]["n_bins"])
        for k in k_values:
            sel = ranking[:k]
            n_gray = int((sel < d_gray).sum())
            for cn, clf in clfs.items():
                pred = _fit_predict(clf, scaler, F[tr][:, sel], y[tr], F[te][:, sel])
                r = _row("fused+mRMR", k, cn, y[te], pred, n_gray, len(sel) - n_gray)
                r["fold"] = fold
                fold_rows.append(r)
    folds = pd.DataFrame(fold_rows)
    metric_cols = ["n_gray", "n_rgb", "accuracy", "precision_macro", "sensitivity_macro", "specificity_macro", "f1_macro"]
    summary = folds.groupby(["k", "classifier"], sort=False)[metric_cols].mean().reset_index()
    return summary, folds
