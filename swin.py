from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import timm
except ImportError as exc:  # pragma: no cover
    raise ImportError("dsswin.swin requires timm (pip install timm)") from exc

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_MODE = {"nearest": "nearest-exact", "bilinear": "bilinear", "bicubic": "bicubic"}


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class EncodedImageDataset(Dataset):
    """Converts 8-bit encodings (n, M, M) or (n, Mc, Mc, 3) to normalized 224 x 224 tensors."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, swin_cfg: dict):
        self.images = images
        self.labels = np.asarray(labels).astype(np.int64)
        self.size = int(swin_cfg["input_size"])
        self.mode = _MODE[swin_cfg["resize_mode"]]
        self.is_gray = images.ndim == 3
        self.replicate = swin_cfg.get("grayscale_channels", "replicate") == "replicate"
        self.normalize = bool(swin_cfg.get("imagenet_normalize", True))

    @property
    def in_chans(self) -> int:
        return 1 if (self.is_gray and not self.replicate) else 3

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(np.ascontiguousarray(self.images[i])).float() / 255.0
        x = x.unsqueeze(0) if self.is_gray else x.permute(2, 0, 1)
        kw = {} if self.mode.startswith("nearest") else {"align_corners": False}
        x = F.interpolate(x.unsqueeze(0), size=(self.size, self.size), mode=self.mode, **kw).squeeze(0)
        if self.is_gray and self.replicate:
            x = x.repeat(3, 1, 1)
        if self.normalize:
            if x.shape[0] == 3:
                mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1); std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
            else:
                mean = torch.tensor([sum(IMAGENET_MEAN) / 3]).view(1, 1, 1); std = torch.tensor([sum(IMAGENET_STD) / 3]).view(1, 1, 1)
            x = (x - mean) / std
        return x, self.labels[i]


def build_model(swin_cfg: dict, in_chans: int, num_classes: int = 2) -> nn.Module:
    return timm.create_model(swin_cfg["model_name"], pretrained=bool(swin_cfg["pretrained"]),
                             num_classes=num_classes, in_chans=in_chans)


@torch.no_grad()
def evaluate(model, loader, device):
    """Mean cross-entropy loss, accuracy, labels and predictions in evaluation mode."""
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    tot, n, ys, ps = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        tot += crit(logits, y).item(); n += len(y)
        ys.append(y.cpu().numpy()); ps.append(logits.argmax(1).cpu().numpy())
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    return tot / n, float((y_all == p_all).mean()), y_all, p_all


def train_stream(train_imgs, train_y, val_imgs, val_y, swin_cfg: dict, seed: int, log=print):
    """Train one Swin stream; returns (best model, history DataFrame)."""
    device = resolve_device(swin_cfg.get("device", "auto"))
    ds_tr = EncodedImageDataset(train_imgs, train_y, swin_cfg)
    ds_va = EncodedImageDataset(val_imgs, val_y, swin_cfg)
    g = torch.Generator(); g.manual_seed(seed)
    bs, nw = int(swin_cfg["batch_size"]), int(swin_cfg.get("num_workers", 0))
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, generator=g, num_workers=nw)
    dl_tr_eval = DataLoader(ds_tr, batch_size=bs, shuffle=False, num_workers=nw)
    dl_va = DataLoader(ds_va, batch_size=bs, shuffle=False, num_workers=nw)

    model = build_model(swin_cfg, ds_tr.in_chans).to(device)
    if swin_cfg["optimizer"].lower() != "adamw":
        raise ValueError("Only AdamW is implemented (as reported).")
    opt = torch.optim.AdamW(model.parameters(), lr=float(swin_cfg["learning_rate"]),
                            weight_decay=float(swin_cfg.get("weight_decay", 0.05)))
    crit = nn.CrossEntropyLoss()

    hist = []
    tr_loss, tr_acc, _, _ = evaluate(model, dl_tr_eval, device)      # epoch 0: before training
    va_loss, va_acc, _, _ = evaluate(model, dl_va, device)
    hist.append({"epoch": 0, "train_loss": tr_loss, "train_accuracy": tr_acc, "val_loss": va_loss, "val_accuracy": va_acc})
    best = (va_acc, -va_loss); best_state = copy.deepcopy(model.state_dict()); best_epoch = 0
    patience = swin_cfg.get("early_stopping_patience")
    since_best = 0
    for epoch in range(1, int(swin_cfg["max_epochs"]) + 1):
        model.train()
        tot, n, correct = 0.0, 0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y); n += len(y); correct += (logits.argmax(1) == y).sum().item()
        va_loss, va_acc, _, _ = evaluate(model, dl_va, device)
        hist.append({"epoch": epoch, "train_loss": tot / n, "train_accuracy": correct / n,
                     "val_loss": va_loss, "val_accuracy": va_acc})
        log(f"epoch {epoch}: train_loss={tot / n:.4f} train_acc={correct / n:.4f} val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
        if (va_acc, -va_loss) > best:
            best = (va_acc, -va_loss); best_state = copy.deepcopy(model.state_dict()); best_epoch = epoch; since_best = 0
        else:
            since_best += 1
            if patience is not None and since_best >= int(patience):
                log(f"early stopping after epoch {epoch}")
                break
    model.load_state_dict(best_state)
    history = pd.DataFrame(hist)
    history.attrs["best_epoch"] = best_epoch
    return model, history


@torch.no_grad()
def extract_features(model, images, swin_cfg: dict) -> np.ndarray:
    """GAP output before the classification layer (Eqs. 11-12)."""
    device = next(model.parameters()).device
    ds = EncodedImageDataset(images, np.zeros(len(images)), swin_cfg)
    dl = DataLoader(ds, batch_size=int(swin_cfg["batch_size"]), shuffle=False)
    model.eval()
    feats = []
    for x, _ in dl:
        h = model.forward_features(x.to(device))
        feats.append(model.forward_head(h, pre_logits=True).cpu().numpy())
    return np.concatenate(feats, axis=0)


def predict(model, images, labels, swin_cfg: dict):
    device = next(model.parameters()).device
    dl = DataLoader(EncodedImageDataset(images, labels, swin_cfg), batch_size=int(swin_cfg["batch_size"]), shuffle=False)
    _, _, y, p = evaluate(model, dl, device)
    return y, p


def save_checkpoint(model, path: str | Path, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str | Path, swin_cfg: dict, in_chans: int) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu")
    cfg = dict(swin_cfg); cfg["pretrained"] = False  # weights come from the checkpoint
    model = build_model(cfg, in_chans)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(resolve_device(swin_cfg.get("device", "auto")))
