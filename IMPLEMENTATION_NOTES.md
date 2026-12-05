# Implementation notes

This document maps the methodological description of the article to the code and lists
every setting that the article does not report. Such settings are implemented as
explicit, configurable choices (tagged `[choice]` in `configs/default.yaml`). They are
implementation decisions of this repository, not verified settings of the experiments
reported in the article, and changing them may change the numerical results.

## 1. Mapping between the article and the code

| Article | Content | Code |
|---|---|---|
| Sec. 2.1 | Target `Diagnosis`; `PatientID` and `DoctorInCharge` removed; 32 predictors in original order; integer-coded categorical variables kept | `dsswin/data.py::load_dataset` |
| Sec. 2.1, Eq. (1) | Feature-wise min-max normalization with training extrema only | `dsswin/encoding.py::MinMaxNormalizer` |
| Sec. 2.2.1, Eq. (2) | Row-major 6 x 6 grayscale grid, zero padding, 8-bit intensities | `dsswin/encoding.py::to_grayscale` |
| Sec. 2.2.1, Eq. (3) | Three consecutive features per RGB pixel, 11 pixels in a 4 x 4 grid, unused channels zero | `dsswin/encoding.py::to_rgb` |
| Sec. 2.2.1 | Resizing to 224 x 224 | `dsswin/swin.py::EncodedImageDataset` |
| Sec. 2.2.2, Fig. 4, Eqs. (4)-(10) | Swin Transformer (W-MSA/SW-MSA, stage depths 2-2-6-2) | `dsswin/swin.py::build_model` (timm) |
| Sec. 2.2.2, Eqs. (11)-(13) | GAP output before the classification layer; feature-level concatenation | `dsswin/swin.py::extract_features`, `dsswin/pipeline.py::fuse` |
| Sec. 2.2.3, Eqs. (14)-(20) | mRMR with the MID criterion, greedy ranking, k = 100, 200, 300, 400, fitted on training data only | `dsswin/mrmr.py`, `dsswin/pipeline.py` |
| Sec. 2.2.4, Eqs. (21)-(22) | SVM, kNN and RF on the selected fused features, fixed hyperparameters | `dsswin/classifiers.py`, `dsswin/pipeline.py` |
| Sec. 2.2.5 | Stratified 80:20 split (1,684/421; 160 Class 0 and 261 Class 1 test records) | `dsswin/data.py::holdout_split`, `scripts/01_prepare_data.py` |
| Sec. 2.2.5 | Swin training: cross-entropy, AdamW, learning rate 1e-4, batch size 16, at most 15 epochs, best validation checkpoint, training partition only | `dsswin/swin.py::train_stream`, `scripts/02_train_swin.py` |
| Sec. 2.2.5 | Downstream 5-fold CV with reused Swin features; scaling and mRMR refitted in each training fold | `dsswin/pipeline.py::run_cv` |
| Sec. 2.2.5, Tables 7-8 | Seven direct-tabular baselines, reported grids, ten 80:20 and ten 70:30 splits (seeds 0-9), nested CV (2 x 5-fold outer, 5-fold inner) | `dsswin/baselines.py`, `scripts/05_tabular_baselines.py` |
| Sec. 2.2.5 | ROC-AUC and PR-AUC from Class 1 probabilities or SVM decision values; Clopper-Pearson intervals; corrected resampled t-test with Holm adjustment; permutation importance on the seed-0 80:20 split; median timing on one CPU core | `dsswin/metrics.py`, `dsswin/baselines.py` |
| Sec. 2.2.5, Table 9 | Encoding ablation on 32 predictors and 36/48/84 pixel values, seeds 0-2 | `dsswin/ablation.py`, `scripts/06_encoding_ablation.py` |
| Sec. 3, Table 1 | Accuracy, sensitivity, specificity, precision, F1 (Class 1 positive); macro averages in Tables 4-6 | `dsswin/metrics.py` |

## 2. Settings not reported in the article

| Setting | Article statement | Choice in this implementation | Rationale |
|---|---|---|---|
| Clipping of normalized held-out values | Not reported (Sec. 2.2.1) | Clip to [0, 1] before quantization | Keeps 8-bit values valid |
| Rounding convention of Eqs. (2)-(3) | Not reported | Round to nearest (`round`); `floor` available | Symmetric quantization error |
| Constant features | Not reported | Normalized value 0 | Avoids division by zero |
| Resize interpolation | Not reported | Exact nearest neighbor | Preserves one value per cell |
| Grayscale channel adaptation | Not reported | Replicate the channel three times; `single` available | Compatible with RGB-pretrained weights |
| Swin variant, embedding dimension, heads, window and patch sizes | Not reported; Fig. 4 depths match Swin-T | `swin_tiny_patch4_window7_224` (timm) | Matches the depicted stage depths |
| Initialization / pretrained weights, frozen layers | Not reported | ImageNet-pretrained, all layers trainable | Common for small training sets |
| Input normalization | Not reported | ImageNet mean and standard deviation | Matches pretrained weights |
| AdamW weight decay | Not reported | 0.05 | Common Swin setting |
| Validation share inside the training partition | Not reported | 20% stratified (1,347 fitting, 337 validation records) | Validation drawn from the training partition only, as reported |
| Checkpoint criterion | "Best validation performance" | Highest validation accuracy, ties broken by lower validation loss | Direct reading of the statement |
| Early stopping | Not reported (RGB curves end at epoch 9) | None by default; `early_stopping_patience` available | Criterion unknown |
| Training metrics in learning curves | Epoch 0 is the evaluation before training | Epoch 0: evaluation pass; later epochs: averages over training mini-batches | Standard practice |
| Data augmentation | Not reported | None | Augmentation would alter the encoded values |
| Normalization of Swin features before classifiers | "Normalization ... fitted on the training folds only" | Min-max scaling fitted on training data | Consistent with Eq. (1) |
| Mutual information estimation for continuous features | Not reported | Equal-frequency discretization into 10 bins, natural logarithm | Standard discrete MI estimator for mRMR |
| Fixed SVM, kNN and RF hyperparameters | Kept fixed, values not reported | scikit-learn defaults (RBF SVM, C = 1, gamma = "scale"; k = 5; 100 trees) | Neutral defaults |
| Downstream CV shuffling seed | Not reported | 0 | Fixed for reproducibility |
| Seed of the downstream 80:20 partition | Not reported | 0 | Fixed for reproducibility |
| Scaler of LR, SVM and kNN baselines | Not specified | Standardization | Common for these models |
| kNN and DT grid values | Ranges only (3-71 neighbors; depth 3-10 or unlimited, leaf size 1-20) | Values listed in the configuration | Cover the reported ranges |
| Nested CV seeds | Not reported | Outer seed 0; inner seed 0 + fold index | Fixed for reproducibility |
| Permutation importance scoring and repeats | Not reported | Accuracy, 30 repeats | Common setting |
| Encoding-ablation tuning | Not fully specified | Same grids as the baselines | Consistent with the baselines |
| Timing boundaries | Not fully specified | Fit time = refit of the selected model; inference = prediction time per test record | Excludes grid search |

## 3. Known differences from the reported evaluation

* The end-to-end single-stream Swin evaluations in the article used separately selected
  record sets (421 grayscale and 317 RGB records) whose selection procedure is not
  documented. This implementation evaluates both single-stream models on the same 421
  test records of the downstream 80:20 split.
* Because several settings above are not reported, numerical results obtained with this
  implementation are not expected to match the article exactly.
* GPU training is not bit-wise deterministic for all operations, even with fixed seeds.
