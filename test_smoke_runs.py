import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dsswin.ablation import run_ablation
from dsswin.baselines import nested_cv, repeated_holdout
from dsswin.pipeline import run_cv, run_holdout
from dsswin.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "smoke.yaml")


def _demo(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 32))
    y = ((X[:, 22] + X[:, 25] - X[:, 23] + rng.normal(0, 0.7, n)) > 0).astype(int)
    return X, y


def test_downstream_holdout_and_cv_with_random_features():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 2, n)
    f_gray = rng.normal(size=(n, 40)) + y[:, None] * 0.3
    f_rgb = rng.normal(size=(n, 50)) + y[:, None] * 0.5
    tr = np.arange(0, 240); te = np.arange(240, n)
    hold = run_holdout(f_gray, f_rgb, y, tr, te, CFG)
    assert len(hold) == 3 * 3 + len(CFG["downstream"]["k_values"]) * 3
    sel = hold[hold["features"] == "fused+mRMR"]
    assert ((sel["n_gray"] + sel["n_rgb"]) == sel["k"]).all()
    summary, folds = run_cv(f_gray, f_rgb, y, CFG)
    assert len(summary) == len(CFG["downstream"]["k_values"]) * 3
    assert folds["fold"].nunique() == CFG["downstream"]["cv_folds"]


def test_baselines_and_nested_cv():
    X, y = _demo()
    per_split, summary, roc = repeated_holdout(X, y, CFG, models=["LR", "SVM", "HGB"], log=lambda *_: None)
    assert set(summary["split"]) == {"80:20", "70:30"}
    assert per_split["accuracy"].between(0, 1).all() and len(roc) > 0
    folds, nsum, tests = nested_cv(X, y, CFG, models=["LR", "kNN", "DT"], log=lambda *_: None)
    assert len(folds) == 3 * 3 and len(tests) == 3 and "p_holm" in tests


def test_encoding_ablation():
    X, y = _demo()
    per_split, summary = run_ablation(X, y, CFG, log=lambda *_: None)
    assert set(summary["n_inputs"]) == {32, 36, 48, 84}


@pytest.mark.parametrize("script", ["01_prepare_data.py", "06_encoding_ablation.py"])
def test_scripts_run_on_demo_csv(tmp_path, script):
    csv = tmp_path / "demo.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_demo_data.py"), "--out", str(csv), "--n", "400"],
                   check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(ROOT / "configs" / "smoke.yaml"),
                    "--data", str(csv), "--out", str(tmp_path / "res")], check=True)
