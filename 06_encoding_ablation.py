from _common import parse_args

from dsswin.ablation import run_ablation
from dsswin.data import load_dataset
from dsswin.utils import ensure_dir


def main():
    args, cfg, out = parse_args(__doc__)
    d = cfg["data"]
    ds = load_dataset(d["csv_path"], d["target"], d["drop_columns"], d["id_column"], d["expected_n_predictors"])
    adir = ensure_dir(out / "ablation")
    per_split, summary = run_ablation(ds.X, ds.y, cfg)
    per_split.to_csv(adir / "per_split.csv", index=False)
    summary.to_csv(adir / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
