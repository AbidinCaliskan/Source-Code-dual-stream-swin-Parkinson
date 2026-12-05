from __future__ import annotations

import math

import numpy as np


class MinMaxNormalizer:
    """Feature-wise min-max normalization with extrema from the training subset (Eq. 1)."""

    def __init__(self, constant_feature_value: float = 0.0):
        self.constant_feature_value = constant_feature_value
        self.min_: np.ndarray | None = None
        self.max_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MinMaxNormalizer":
        X = np.asarray(X, dtype=float)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.min_ is None:
            raise RuntimeError("Call fit() first.")
        X = np.asarray(X, dtype=float)
        rng = self.max_ - self.min_
        const = rng == 0
        safe = np.where(const, 1.0, rng)
        Z = (X - self.min_) / safe
        Z[:, const] = self.constant_feature_value
        return Z  # held-out values may fall outside [0, 1]

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def grid_size(n_features: int) -> int:
    """M = ceil(sqrt(N)) for the grayscale grid."""
    return math.ceil(math.sqrt(n_features))


def rgb_grid_size(n_features: int) -> tuple[int, int]:
    """Return (P, Mc) with P = ceil(N/3) occupied pixels and Mc = ceil(sqrt(P))."""
    p = math.ceil(n_features / 3)
    return p, math.ceil(math.sqrt(p))


def _quantize(Z: np.ndarray, g_min: int, g_max: int, rounding: str, clip: bool) -> np.ndarray:
    V = Z * (g_max - g_min)  # Eq. (2)/(3): f_hat * (g_max - g_min)
    if rounding == "round":
        V = np.rint(V)
    elif rounding == "floor":
        V = np.floor(V)
    else:
        raise ValueError("rounding must be 'round' or 'floor'")
    if clip:
        V = np.clip(V, g_min, g_max)
    elif (V < g_min).any() or (V > g_max).any():
        raise ValueError(f"Values outside [{g_min}, {g_max}]; enable clipping or use a different policy.")
    return V.astype(np.uint8)


def to_grayscale(Z: np.ndarray, g_min: int = 0, g_max: int = 255, rounding: str = "round",
                 clip: bool = True) -> np.ndarray:
    """Encode normalized vectors (n, N) as 8-bit grayscale images (n, M, M), Eq. (2)."""
    n, N = Z.shape
    M = grid_size(N)
    flat = np.zeros((n, M * M), dtype=float)
    flat[:, :N] = Z  # row-major placement, k = u * M + v + 1 (one-based)
    img = _quantize(flat, g_min, g_max, rounding, clip)
    img[:, N:] = 0  # zero padding stays zero
    return img.reshape(n, M, M)


def to_rgb(Z: np.ndarray, g_min: int = 0, g_max: int = 255, rounding: str = "round",
           clip: bool = True) -> np.ndarray:
    """Encode normalized vectors (n, N) as 24-bit RGB images (n, Mc, Mc, 3), Eq. (3)."""
    n, N = Z.shape
    _, Mc = rgb_grid_size(N)
    flat = np.zeros((n, Mc * Mc * 3), dtype=float)
    flat[:, :N] = Z  # feature index 3j + c + 1 -> pixel j, channel c
    img = _quantize(flat, g_min, g_max, rounding, clip)
    img[:, N:] = 0
    return img.reshape(n, Mc, Mc, 3)


def encode_records(X_train: np.ndarray, X_all: np.ndarray, enc_cfg: dict):
    """Fit normalization on X_train and encode X_all into grayscale and RGB images."""
    norm = MinMaxNormalizer(constant_feature_value=enc_cfg.get("constant_feature_value", 0.0)).fit(X_train)
    Z = norm.transform(X_all)
    kw = dict(g_min=enc_cfg.get("g_min", 0), g_max=enc_cfg.get("g_max", 255),
              rounding=enc_cfg.get("rounding", "round"), clip=enc_cfg.get("clip_out_of_range", True))
    return to_grayscale(Z, **kw), to_rgb(Z, **kw), norm
