from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from .baselines import build_models, tune_and_fit
from .classifiers import make_fixed_classifiers
from .data import holdout_split
from .encoding import encode_records

NAME_MAP = {"svm": "SVM", "knn": "kNN", "rf": "RF"}


def representations(X_tr_raw, X_raw, enc_cfg):
    gray, rgb, _ = encode_records(X_tr_raw, X_raw, enc_cfg)
    g = gray.reshape(len(X_raw), -1).astype(float)
    c = rgb.reshape(len(X_raw), -1).astype(float)
    return {"original": X_raw, "grayscale_8bit": g, "rgb_8bit": c, "fused_8bit": np.concatenate([g, c], axis=1)}


def run_ablation(X, y, cfg, log=print):
    a = cfg["ablation"]
    models = [NAME_MAP[m] for m in a["models"]]
    rows = []
    for test_size in a["test_sizes"]:
        for seed in a["seeds"]:
            tr, te = holdout_split(y, test_size, seed)
            reps = representations(X[tr], X, cfg["encoding"])
            for rep_name, R in reps.items():
                if a["tuning"] == "grid":
                    for name, (est, grid) in build_models(cfg, seed, models).items():
                        gs = tune_and_fit(est, grid, R[tr], y[tr], cfg, seed)
                        acc = float((gs.predict(R[te]) == y[te]).mean())
                        rows.append({"split": f"{round((1 - test_size) * 100)}:{round(test_size * 100)}", "seed": seed,
                                     "representation": rep_name, "n_inputs": R.shape[1], "model": name, "accuracy": acc})
                else:
                    for name, clf in make_fixed_classifiers(cfg).items():
                        m = clone(clf).fit(R[tr], y[tr])
                        acc = float((m.predict(R[te]) == y[te]).mean())
                        rows.append({"split": f"{round((1 - test_size) * 100)}:{round(test_size * 100)}", "seed": seed,
                                     "representation": rep_name, "n_inputs": R.shape[1], "model": name, "accuracy": acc})
                log(f"[ablation] test_size={test_size} seed={seed} {rep_name} done")
    per_split = pd.DataFrame(rows)
    summary = per_split.groupby(["split", "representation", "n_inputs", "model"], sort=False)["accuracy"].mean().reset_index()
    return per_split, summary
