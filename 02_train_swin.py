from _common import parse_args

import numpy as np

from dsswin.metrics import binary_metrics, per_class_metrics
from dsswin.plots import plot_learning_curves
from dsswin.utils import ensure_dir, save_json


def extra(p):
    p.add_argument("--stream", choices=["gray", "rgb"], required=True)


def main():
    args, cfg, out = parse_args(__doc__, extra)
    from dsswin import swin  # imported here so that a missing PyTorch gives a clear error

    enc = np.load(out / "prepared" / "encodings.npz", allow_pickle=False)
    imgs, y = enc[args.stream], enc["y"]
    fit_idx, val_idx, test_idx = enc["fit_idx"], enc["val_idx"], enc["test_idx"]
    sdir = ensure_dir(out / "swin")
    model, hist = swin.train_stream(imgs[fit_idx], y[fit_idx], imgs[val_idx], y[val_idx], cfg["swin"],
                                    seed=int(cfg.get("seed", 0)))
    hist.to_csv(sdir / f"{args.stream}_history.csv", index=False)
    plot_learning_curves(hist, sdir / f"{args.stream}_learning_curves.png", title=args.stream)
    in_chans = 1 if (args.stream == "gray" and cfg["swin"]["grayscale_channels"] == "single") else 3
    swin.save_checkpoint(model, sdir / f"{args.stream}_best.pt",
                         {"stream": args.stream, "in_chans": in_chans, "best_epoch": hist.attrs.get("best_epoch")})
    yt, yp = swin.predict(model, imgs[test_idx], y[test_idx], cfg["swin"])
    res = {"per_class": per_class_metrics(yt, yp), "confusion": {k: v for k, v in binary_metrics(yt, yp).items()
                                                                if k in ("TN", "FP", "FN", "TP")},
           "best_epoch": hist.attrs.get("best_epoch"), "n_test": int(len(yt))}
    save_json(res, sdir / f"{args.stream}_single_stream_test_metrics.json")
    print(res)


if __name__ == "__main__":
    main()
