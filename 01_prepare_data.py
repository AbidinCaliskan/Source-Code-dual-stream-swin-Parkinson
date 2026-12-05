from _common import parse_args

import numpy as np

from dsswin.data import holdout_split, load_dataset
from dsswin.encoding import encode_records
from dsswin.utils import ensure_dir, save_json
from sklearn.model_selection import train_test_split


def main():
    args, cfg, out = parse_args(__doc__)
    d = cfg["data"]
    ds = load_dataset(d["csv_path"], d["target"], d["drop_columns"], d["id_column"], d["expected_n_predictors"])
    s = cfg["split"]
    train_idx, test_idx = holdout_split(ds.y, s["test_size"], s["random_state"])
    # validation subset for Swin checkpoint selection, drawn from the training partition only
    fit_idx, val_idx = train_test_split(train_idx, test_size=s["swin_val_size"], stratify=ds.y[train_idx],
                                        random_state=s["random_state"])
    # normalization extrema from the training partition only (Sec. 2.1, 2.2.1)
    gray, rgb, norm = encode_records(ds.X[train_idx], ds.X, cfg["encoding"])
    pdir = ensure_dir(out / "prepared")
    np.savez_compressed(pdir / "encodings.npz", ids=ds.ids, y=ds.y, gray=gray, rgb=rgb,
                        train_idx=train_idx, fit_idx=np.sort(fit_idx), val_idx=np.sort(val_idx), test_idx=test_idx,
                        feature_names=np.array(ds.feature_names), norm_min=norm.min_, norm_max=norm.max_)
    summary = {
        "n_records": int(len(ds.y)), "n_predictors": int(ds.X.shape[1]),
        "class_counts": {str(c): int((ds.y == c).sum()) for c in (0, 1)},
        "train": int(len(train_idx)), "test": int(len(test_idx)),
        "test_class_counts": {str(c): int((ds.y[test_idx] == c).sum()) for c in (0, 1)},
        "swin_fit": int(len(fit_idx)), "swin_val": int(len(val_idx)),
        "gray_shape": list(gray.shape[1:]), "rgb_shape": list(rgb.shape[1:]),
    }
    save_json(summary, pdir / "split_summary.json")
    print(summary)


if __name__ == "__main__":
    main()
