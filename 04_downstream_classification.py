from _common import parse_args

import numpy as np

from dsswin.pipeline import run_cv, run_holdout
from dsswin.utils import ensure_dir


def extra(p):
    p.add_argument("--features", default=None, help="feature file (default: <out>/features/swin_features.npz)")


def main():
    args, cfg, out = parse_args(__doc__, extra)
    path = args.features or (out / "features" / "swin_features.npz")
    f = np.load(path, allow_pickle=False)
    f_gray, f_rgb, y = f["f_gray"], f["f_rgb"], f["y"].astype(int)
    ddir = ensure_dir(out / "downstream")
    hold = run_holdout(f_gray, f_rgb, y, f["train_idx"], f["test_idx"], cfg)
    hold.to_csv(ddir / "holdout_results.csv", index=False)
    print(hold.round(4).to_string(index=False))
    summary, folds = run_cv(f_gray, f_rgb, y, cfg)
    summary.to_csv(ddir / "cv_summary.csv", index=False)
    folds.to_csv(ddir / "cv_folds.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
