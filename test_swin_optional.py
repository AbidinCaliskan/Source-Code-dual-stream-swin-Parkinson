import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from dsswin import swin  # noqa: E402
from dsswin.utils import load_config  # noqa: E402
from pathlib import Path  # noqa: E402

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml")["swin"]


def test_dataset_shapes_and_feature_extraction():
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, (4, 6, 6), dtype=np.uint8)
    rgb = rng.integers(0, 256, (4, 4, 4, 3), dtype=np.uint8)
    ds_g = swin.EncodedImageDataset(gray, np.zeros(4), CFG)
    ds_c = swin.EncodedImageDataset(rgb, np.zeros(4), CFG)
    assert ds_g[0][0].shape == (3, 224, 224) and ds_c[0][0].shape == (3, 224, 224)
    model = swin.build_model({**CFG, "device": "cpu"}, in_chans=3)
    feats = swin.extract_features(model, gray[:2], {**CFG, "batch_size": 2})
    assert feats.ndim == 2 and feats.shape[0] == 2


@pytest.mark.slow
def test_one_epoch_training_runs():
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (16, 6, 6), dtype=np.uint8); y = np.array([0, 1] * 8)
    model, hist = swin.train_stream(imgs[:12], y[:12], imgs[12:], y[12:], {**CFG, "device": "cpu", "batch_size": 4}, seed=0)
    assert list(hist["epoch"]) == [0, 1]
