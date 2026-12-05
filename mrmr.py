from __future__ import annotations

import numpy as np


def discretize(X: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Equal-frequency discretization of each column into integer codes 0..n_bins-1."""
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    codes = np.empty((n, d), dtype=np.int64)
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    for j in range(d):
        edges = np.unique(np.quantile(X[:, j], qs))
        codes[:, j] = np.searchsorted(edges, X[:, j], side="right")
    return codes


def _entropy_terms(counts: np.ndarray, n: int) -> np.ndarray:
    p = counts / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, p * np.log(p), 0.0)


def mutual_info_with(codes: np.ndarray, target: np.ndarray, n_bins_x: int, n_bins_t: int) -> np.ndarray:
    """I(x_j; t) for every column j of ``codes`` against one discrete vector ``target``.

    Vectorized via a single bincount over joint codes; natural logarithm.
    """
    n, d = codes.shape
    joint = codes * n_bins_t + target[:, None]
    offsets = (np.arange(d) * (n_bins_x * n_bins_t))[None, :]
    jc = np.bincount((joint + offsets).ravel(), minlength=d * n_bins_x * n_bins_t)
    jc = jc.reshape(d, n_bins_x, n_bins_t).astype(float)
    px = jc.sum(axis=2)                          # (d, bx)
    pt = np.bincount(target, minlength=n_bins_t).astype(float)  # (bt,)
    h_joint = -_entropy_terms(jc, n).sum(axis=(1, 2))
    h_x = -_entropy_terms(px, n).sum(axis=1)
    h_t = -_entropy_terms(pt, n).sum()
    return h_x + h_t - h_joint


def mrmr_rank(X: np.ndarray, y: np.ndarray, k: int, n_bins: int = 10) -> np.ndarray:
    """Return the indices of the first ``k`` features of the greedy MID ranking."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(np.int64)
    n, d = X.shape
    k = int(min(k, d))
    codes = discretize(X, n_bins)
    bx = int(codes.max()) + 1
    _, y_codes = np.unique(y, return_inverse=True)
    by = int(y_codes.max()) + 1
    relevance = mutual_info_with(codes, y_codes, bx, by)
    selected = [int(np.argmax(relevance))]
    redundancy_sum = np.zeros(d)
    candidate = np.ones(d, dtype=bool)
    candidate[selected[0]] = False
    for _ in range(1, k):
        last = selected[-1]
        redundancy_sum += mutual_info_with(codes, codes[:, last], bx, bx)
        score = relevance - redundancy_sum / len(selected)
        score[~candidate] = -np.inf
        nxt = int(np.argmax(score))
        selected.append(nxt)
        candidate[nxt] = False
    return np.asarray(selected, dtype=int)


class MRMRSelector:
    """scikit-learn style wrapper: fit on training data, transform held-out data."""

    def __init__(self, k: int, n_bins: int = 10):
        self.k = k
        self.n_bins = n_bins
        self.ranking_: np.ndarray | None = None

    def fit(self, X, y):
        self.ranking_ = mrmr_rank(X, y, self.k, self.n_bins)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.ranking_]

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
