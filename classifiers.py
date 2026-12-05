from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC


def make_fixed_classifiers(cfg: dict) -> dict:
    c = cfg["classifiers"]
    return {
        "SVM": SVC(**c["svm"]),
        "kNN": KNeighborsClassifier(**c["knn"]),
        "RF": RandomForestClassifier(**c["rf"]),
    }


def make_feature_scaler(name: str):
    if name == "minmax":
        return MinMaxScaler()
    if name == "standard":
        return StandardScaler()
    raise ValueError("feature_scaler must be 'minmax' or 'standard'")
