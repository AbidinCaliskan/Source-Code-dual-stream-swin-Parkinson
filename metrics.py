from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def confusion(y_true, y_pred):
    """Return TN, FP, FN, TP with Class 1 as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def _div(a, b):
    return float(a) / float(b) if b else 0.0


def binary_metrics(y_true, y_pred) -> dict:
    """Table 1 metrics with Class 1 as positive, plus balanced accuracy."""
    tn, fp, fn, tp = confusion(y_true, y_pred)
    se = _div(tp, tp + fn)
    sp = _div(tn, tn + fp)
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": _div(tp + tn, tp + tn + fp + fn),
        "sensitivity": se,
        "specificity": sp,
        "precision": _div(tp, tp + fp),
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (se + sp) / 2,
    }


def per_class_metrics(y_true, y_pred) -> dict:
    """Per-class precision, sensitivity (recall), specificity and F1 (Tables 2 and 3)."""
    out = {}
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    for cls in (0, 1):
        t = (y_true == cls).astype(int); p = (y_pred == cls).astype(int)
        m = binary_metrics(t, p)
        out[f"class{cls}"] = {k: m[k] for k in ("precision", "sensitivity", "specificity", "f1")}
    out["accuracy"] = float((y_true == y_pred).mean())
    out["balanced_accuracy"] = binary_metrics(y_true, y_pred)["balanced_accuracy"]
    return out


def macro_metrics(y_true, y_pred) -> dict:
    """Macro-averaged metrics used in Tables 4-6.

    With two classes, macro sensitivity and macro specificity both equal balanced accuracy.
    """
    pc = per_class_metrics(y_true, y_pred)
    mac = {k: (pc["class0"][k] + pc["class1"][k]) / 2 for k in ("precision", "sensitivity", "specificity", "f1")}
    mac["accuracy"] = pc["accuracy"]
    return mac


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) confidence interval for a binomial proportion."""
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def score_metrics(y_true, scores) -> dict:
    """ROC-AUC and average precision (reported as PR-AUC) from continuous Class 1 scores."""
    return {"roc_auc": float(roc_auc_score(y_true, scores)),
            "pr_auc": float(average_precision_score(y_true, scores))}


def corrected_resampled_ttest(scores_a, scores_b, n_train: int, n_test: int) -> tuple[float, float]:
    """Corrected resampled t-test (Nadeau & Bengio, 2003) for paired resampling scores.

    Variance is inflated by (1/J + n_test/n_train), J = number of resamples.
    Returns (t statistic, two-sided p-value).
    """
    d = np.asarray(scores_a, float) - np.asarray(scores_b, float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def holm_adjust(pvalues) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values."""
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
