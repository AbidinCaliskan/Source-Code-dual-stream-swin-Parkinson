from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .data import holdout_split
from .metrics import binary_metrics, corrected_resampled_ttest, holm_adjust, macro_metrics, score_metrics

MODEL_ORDER = ["LR", "SVM", "kNN", "DT", "RF", "GB", "HGB"]
SCALED = {"LR", "SVM", "kNN"}


def _scaler(name):
    return StandardScaler() if name == "standard" else MinMaxScaler()


def build_models(cfg: dict, seed: int, models=None) -> dict:
    """Return {name: (estimator, param_grid)} for the requested models."""
    g = cfg["baselines"]["grids"]
    base = {
        "LR": (LogisticRegression(max_iter=5000), g["lr"]),
        "SVM": (SVC(kernel="rbf"), g["svm"]),
        "kNN": (KNeighborsClassifier(), g["knn"]),
        "DT": (DecisionTreeClassifier(random_state=seed), g["dt"]),
        "RF": (RandomForestClassifier(random_state=seed, n_jobs=cfg["baselines"]["n_jobs"]), g["rf"]),
        "GB": (GradientBoostingClassifier(random_state=seed), g["gb"]),
        "HGB": (HistGradientBoostingClassifier(random_state=seed), g["hgb"]),
    }
    out = {}
    for name in (models or MODEL_ORDER):
        est, grid = base[name]
        if name in SCALED:
            est = Pipeline([("scaler", _scaler(cfg["baselines"]["scaler"])), ("clf", est)])
            grid = {f"clf__{k}": v for k, v in grid.items()}
        out[name] = (est, grid)
    return out


def continuous_scores(model, X) -> np.ndarray:
    """Class 1 probabilities, or SVM decision values when probabilities are unavailable."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


def tune_and_fit(est, grid, X_tr, y_tr, cfg, seed):
    cv = StratifiedKFold(n_splits=cfg["baselines"]["inner_cv_folds"], shuffle=True, random_state=seed)
    gs = GridSearchCV(est, grid, cv=cv, scoring="accuracy", n_jobs=cfg["baselines"]["n_jobs"], refit=True)
    gs.fit(X_tr, y_tr)
    return gs


def _evaluate(gs, X_te, y_te) -> dict:
    t0 = time.perf_counter()
    pred = gs.predict(X_te)
    infer_ms = (time.perf_counter() - t0) * 1000 / len(y_te)
    scores = continuous_scores(gs.best_estimator_, X_te)
    b = binary_metrics(y_te, pred)
    m = macro_metrics(y_te, pred)
    s = score_metrics(y_te, scores)
    return {"accuracy": b["accuracy"], "balanced_accuracy": b["balanced_accuracy"],
            "sensitivity": b["sensitivity"], "specificity": b["specificity"],
            "precision_macro": m["precision"], "f1_macro": m["f1"], **s,
            "fit_time_s": gs.refit_time_, "inference_ms_per_record": infer_ms,
            "best_params": str(gs.best_params_)}, scores


def repeated_holdout(X, y, cfg, models=None, log=print):
    """Ten stratified hold-out splits per ratio (Table 7); ROC data for seed 0 (Fig. 12)."""
    rows, roc_rows = [], []
    for test_size in cfg["baselines"]["test_sizes"]:
        for seed in cfg["baselines"]["seeds"]:
            tr, te = holdout_split(y, test_size, seed)
            for name, (est, grid) in build_models(cfg, seed, models).items():
                gs = tune_and_fit(est, grid, X[tr], y[tr], cfg, seed)
                res, scores = _evaluate(gs, X[te], y[te])
                rows.append({"split": f"{round((1 - test_size) * 100)}:{round(test_size * 100)}", "seed": seed,
                             "model": name, "n_test": len(te), **res})
                if seed == cfg["baselines"]["seeds"][0]:
                    fpr, tpr, _ = roc_curve(y[te], scores)
                    roc_rows += [{"split": rows[-1]["split"], "model": name, "fpr": a, "tpr": b}
                                 for a, b in zip(fpr, tpr)]
                log(f"[holdout] {rows[-1]['split']} seed={seed} {name}: acc={res['accuracy']:.3f}")
    per_split = pd.DataFrame(rows)
    return per_split, summarize_holdout(per_split), pd.DataFrame(roc_rows)


def summarize_holdout(per_split: pd.DataFrame) -> pd.DataFrame:
    g = per_split.groupby(["split", "model"], sort=False)
    out = g[["accuracy", "balanced_accuracy", "precision_macro", "f1_macro", "roc_auc", "pr_auc"]].mean()
    out["accuracy_min"] = g["accuracy"].min()
    out["accuracy_max"] = g["accuracy"].max()
    return out.reset_index()


def nested_cv(X, y, cfg, models=None, log=print):
    """Nested CV (Table 8) and exploratory corrected resampled t-tests with Holm adjustment."""
    b = cfg["baselines"]
    outer = RepeatedStratifiedKFold(n_splits=b["nested_outer_folds"], n_repeats=b["nested_repeats"],
                                    random_state=b["nested_random_state"])
    rows = []
    for i, (tr, te) in enumerate(outer.split(X, y)):
        for name, (est, grid) in build_models(cfg, b["nested_random_state"], models).items():
            gs = tune_and_fit(est, grid, X[tr], y[tr], cfg, b["nested_random_state"] + i)
            res, _ = _evaluate(gs, X[te], y[te])
            rows.append({"outer_fold": i, "model": name, "n_train": len(tr), "n_test": len(te), **res})
            log(f"[nested] fold={i} {name}: acc={res['accuracy']:.3f}")
    folds = pd.DataFrame(rows)
    g = folds.groupby("model", sort=False)
    summary = g[["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1_macro", "roc_auc", "pr_auc"]].mean()
    summary["fit_time_s_median"] = g["fit_time_s"].median()
    summary["inference_ms_median"] = g["inference_ms_per_record"].median()
    summary = summary.reset_index()
    tests = pairwise_tests(folds)
    return folds, summary, tests


def pairwise_tests(folds: pd.DataFrame) -> pd.DataFrame:
    names = list(dict.fromkeys(folds["model"]))
    acc = folds.pivot(index="outer_fold", columns="model", values="accuracy")
    n_train = int(folds["n_train"].mean()); n_test = int(folds["n_test"].mean())
    rows = []
    for a, b_ in itertools.combinations(names, 2):
        t, p = corrected_resampled_ttest(acc[a], acc[b_], n_train, n_test)
        rows.append({"model_a": a, "model_b": b_, "mean_diff": float((acc[a] - acc[b_]).mean()), "t": t, "p": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm_adjust(out["p"].to_numpy())
    return out


def hgb_permutation_importance(X, y, feature_names, cfg, seed: int = 0) -> pd.DataFrame:
    """Permutation importance of the tuned HGB model on the seed-0 80:20 test split."""
    tr, te = holdout_split(y, 0.20, seed)
    est, grid = build_models(cfg, seed, ["HGB"])["HGB"]
    gs = tune_and_fit(est, grid, X[tr], y[tr], cfg, seed)
    r = permutation_importance(gs.best_estimator_, X[te], y[te], scoring=cfg["baselines"]["permutation_importance_scoring"],
                               n_repeats=cfg["baselines"]["permutation_importance_repeats"], random_state=seed,
                               n_jobs=cfg["baselines"]["n_jobs"])
    df = pd.DataFrame({"feature": feature_names, "importance_mean": r.importances_mean, "importance_std": r.importances_std})
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
