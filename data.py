from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass
class Dataset:
    X: np.ndarray            # (n, p) raw predictors in original column order
    y: np.ndarray            # (n,) binary label (Class 1 = positive)
    ids: np.ndarray          # (n,) record identifiers
    feature_names: list[str]


def load_dataset(csv_path: str, target: str = "Diagnosis",
                 drop_columns=("PatientID", "DoctorInCharge"), id_column: str = "PatientID",
                 expected_n_predictors: int | None = 32) -> Dataset:
    """Load the Kaggle CSV file and return predictors, label and identifiers.

    The target column and the identifier/constant columns are removed; the remaining
    predictors are kept in their original column order (Sec. 2.1). Integer-coded
    categorical variables are kept as numbers, as in the article.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in [target, *drop_columns] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found in {csv_path}: {missing}")
    if df.isna().any().any():
        raise ValueError("The dataset contains missing values; the article reports none.")
    ids = df[id_column].to_numpy() if id_column in df.columns else np.arange(len(df))
    y = df[target].to_numpy().astype(int)
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("The target must be binary (0/1).")
    X_df = df.drop(columns=[target, *drop_columns])
    non_numeric = X_df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric predictors found: {non_numeric}")
    if expected_n_predictors is not None and X_df.shape[1] != expected_n_predictors:
        warnings.warn(f"Expected {expected_n_predictors} predictors, found {X_df.shape[1]}.")
    return Dataset(X=X_df.to_numpy(dtype=float), y=y, ids=ids, feature_names=X_df.columns.tolist())


def holdout_split(y: np.ndarray, test_size: float, random_state: int):
    """Stratified hold-out split returning (train_idx, test_idx)."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=random_state)
    return np.sort(tr), np.sort(te)


def cv_folds(y: np.ndarray, n_splits: int, random_state: int):
    """Stratified K-fold indices (list of (train_idx, test_idx))."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(np.zeros(len(y)), y))
