import numpy as np

from dsswin.encoding import MinMaxNormalizer, grid_size, rgb_grid_size, to_grayscale, to_rgb


def test_grid_sizes_for_32_predictors():
    assert grid_size(32) == 6
    assert rgb_grid_size(32) == (11, 4)


def test_minmax_uses_training_extrema_and_handles_constants():
    X_tr = np.array([[0.0, 5.0, 2.0], [10.0, 5.0, 4.0]])
    X_te = np.array([[20.0, 5.0, 3.0]])
    norm = MinMaxNormalizer(constant_feature_value=0.0).fit(X_tr)
    Z = norm.transform(X_te)
    assert np.allclose(Z, [[2.0, 0.0, 0.5]])  # out-of-range value kept before quantization


def test_grayscale_row_major_and_zero_padding():
    Z = np.linspace(0, 1, 32)[None, :]
    img = to_grayscale(Z)
    assert img.shape == (1, 6, 6) and img.dtype == np.uint8
    flat = img.reshape(-1)
    assert np.array_equal(flat[:32], np.rint(Z[0] * 255).astype(np.uint8))  # k = u*M + v + 1
    assert np.all(flat[32:] == 0)
    assert img[0, 0, 1] == flat[1] and img[0, 1, 0] == flat[6]


def test_rgb_channel_assignment_and_padding():
    Z = (np.arange(1, 33) / 32.0)[None, :]
    img = to_rgb(Z)
    assert img.shape == (1, 4, 4, 3)
    q = np.rint(Z[0] * 255).astype(np.uint8)
    assert tuple(img[0, 0, 0]) == (q[0], q[1], q[2])          # f1 -> R, f2 -> G, f3 -> B
    assert tuple(img[0, 0, 1]) == (q[3], q[4], q[5])
    assert tuple(img[0, 2, 2]) == (q[30], q[31], 0)           # pixel j = 10 holds f31, f32
    assert np.all(img.reshape(-1)[32:] == 0)                  # 11 occupied pixels, rest zero


def test_clipping_and_rounding_options():
    Z = np.array([[-0.2, 1.3, 0.5]])
    g = to_grayscale(Z, clip=True, rounding="round").reshape(-1)
    assert g[0] == 0 and g[1] == 255 and g[2] == 128
    g2 = to_grayscale(Z, clip=True, rounding="floor").reshape(-1)
    assert g2[2] == 127
