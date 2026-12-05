import numpy as np
from sklearn.metrics import mutual_info_score

from dsswin.mrmr import discretize, mrmr_rank, mutual_info_with


def test_mutual_information_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    y = (X[:, 0] + 0.3 * rng.normal(size=500) > 0).astype(int)
    codes = discretize(X, 10)
    mi = mutual_info_with(codes, y, int(codes.max()) + 1, 2)
    ref = [mutual_info_score(codes[:, j], y) for j in range(4)]
    assert np.allclose(mi, ref, atol=1e-10)


def test_mrmr_prefers_relevant_and_non_redundant_features():
    rng = np.random.default_rng(1)
    n = 1000
    a = rng.normal(size=n); b = rng.normal(size=n)
    y = ((a + b) > 0).astype(int)
    noise = rng.normal(size=(n, 3))
    X = np.column_stack([a, a + 1e-3 * rng.normal(size=n), b, noise])  # col 1 duplicates col 0
    rank = mrmr_rank(X, y, k=3, n_bins=10)
    assert rank[0] in (0, 1, 2)
    assert set(rank[:2]) in ({0, 2}, {1, 2})  # the duplicate is not chosen second


def test_ranking_is_prefix_consistent():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 30)); y = rng.integers(0, 2, 300)
    r10 = mrmr_rank(X, y, 10); r20 = mrmr_rank(X, y, 20)
    assert np.array_equal(r10, r20[:10]) and len(set(r20)) == 20
