from _common import parse_args

import numpy as np

from dsswin.utils import ensure_dir


def main():
    args, cfg, out = parse_args(__doc__)
    import torch
    from dsswin import swin

    enc = np.load(out / "prepared" / "encodings.npz", allow_pickle=False)
    feats = {}
    for stream in ("gray", "rgb"):
        ckpt = out / "swin" / f"{stream}_best.pt"
        in_chans = torch.load(ckpt, map_location="cpu")["meta"]["in_chans"]
        model = swin.load_checkpoint(ckpt, cfg["swin"], in_chans)
        feats[stream] = swin.extract_features(model, enc[stream], cfg["swin"])
        print(stream, feats[stream].shape)
    fdir = ensure_dir(out / "features")
    np.savez_compressed(fdir / "swin_features.npz", f_gray=feats["gray"], f_rgb=feats["rgb"], y=enc["y"],
                        ids=enc["ids"], train_idx=enc["train_idx"], test_idx=enc["test_idx"])


if __name__ == "__main__":
    main()
