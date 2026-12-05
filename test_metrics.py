import numpy as np

from dsswin.metrics import binary_metrics, clopper_pearson, corrected_resampled_ttest, holm_adjust, macro_metrics


def _labels(tn, fp, fn, tp):
    y = np.r_[np.zeros(tn + fp), np.ones(fn + tp)].astype(int)
    p = np.r_[np.zeros(tn), np.ones(fp), np.zeros(fn), np.ones(tp)].astype(int)
    return y, p


def test_metrics_reproduce_grayscale_confusion_matrix_values():
    # Fig. 8 counts reported in the article: TN=131, FP=31, FN=25, TP=234
    y, p = _labels(131, 31, 25, 234)
    m = binary_metrics(y, p)
    assert round(m["accuracy"], 4) == 0.8670
    assert round(m["sensitivity"], 4) == 0.9035
    assert round(m["specificity"], 4) == 0.8086
    assert round(m["balanced_accuracy"], 4) == 0.8561


def test_macro_sensitivity_equals_balanced_accuracy():
    y, p = _labels(90, 28, 22, 177)
    mac = macro_metrics(y, p)
    assert np.isclose(mac["sensitivity"], mac["specificity"])
    assert np.isclose(mac["sensitivity"], binary_metrics(y, p)["balanced_accuracy"])


def test_clopper_pearson_for_reported_pipeline_accuracy():
    lo, hi = clopper_pearson(383, 421)  # 383 of 421 correct, reported 0.878-0.935
    assert round(lo, 3) == 0.878 and round(hi, 3) == 0.935


def test_holm_adjustment():
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_corrected_ttest_identical_scores():
    t, p = corrected_resampled_ttest([0.8, 0.9], [0.8, 0.9], 1684, 421)
    assert t == 0.0 and p == 1.0
