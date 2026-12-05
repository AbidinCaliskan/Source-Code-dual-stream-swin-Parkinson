from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot_learning_curves(hist: pd.DataFrame, path, title: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, label in [(axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")]:
        ax.plot(hist["epoch"], hist[f"train_{key}"], "-o", ms=3.5, label=f"Training {key}")
        ax.plot(hist["epoch"], hist[f"val_{key}"], "-s", ms=3.5, label=f"Validation {key}")
        ax.set_xlabel("Epoch"); ax.set_ylabel(label); ax.grid(alpha=0.3); ax.legend()
        ax.set_xticks(hist["epoch"])
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_roc(roc: pd.DataFrame, path) -> None:
    splits = list(dict.fromkeys(roc["split"]))
    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 4.5), squeeze=False)
    for ax, sp in zip(axes[0], splits):
        sub = roc[roc["split"] == sp]
        for model in dict.fromkeys(sub["model"]):
            m = sub[sub["model"] == model]
            ax.plot(m["fpr"], m["tpr"], label=model)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(f"Seed 0, {sp}"); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
