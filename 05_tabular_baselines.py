from _common import parse_args

from dsswin.baselines import hgb_permutation_importance, nested_cv, repeated_holdout
from dsswin.data import load_dataset
from dsswin.plots import plot_roc
from dsswin.utils import ensure_dir


def extra(p):
    p.add_argument("--models", nargs="*", default=None, help="subset of LR SVM kNN DT RF GB HGB")
    p.add_argument("--skip-nested", action="store_true")


def main():
    args, cfg, out = parse_args(__doc__, extra)
    d = cfg["data"]
    ds = load_dataset(d["csv_path"], d["target"], d["drop_columns"], d["id_column"], d["expected_n_predictors"])
    bdir = ensure_dir(out / "baselines")
    per_split, summary, roc = repeated_holdout(ds.X, ds.y, cfg, args.models)
    per_split.to_csv(bdir / "holdout_per_split.csv", index=False)
    summary.to_csv(bdir / "holdout_summary.csv", index=False)
    roc.to_csv(bdir / "roc_seed0.csv", index=False)
    plot_roc(roc, bdir / "roc_seed0.png")
    print(summary.round(3).to_string(index=False))
    if not args.skip_nested:
        folds, nsum, tests = nested_cv(ds.X, ds.y, cfg, args.models)
        folds.to_csv(bdir / "nested_cv_folds.csv", index=False)
        nsum.to_csv(bdir / "nested_cv_summary.csv", index=False)
        tests.to_csv(bdir / "pairwise_tests.csv", index=False)
        print(nsum.round(3).to_string(index=False))
    if args.models is None or "HGB" in args.models:
        imp = hgb_permutation_importance(ds.X, ds.y, ds.feature_names, cfg, seed=cfg["baselines"]["seeds"][0])
        imp.to_csv(bdir / "hgb_permutation_importance.csv", index=False)


if __name__ == "__main__":
    main()
