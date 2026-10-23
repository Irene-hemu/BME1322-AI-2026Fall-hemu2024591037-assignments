# Bernoulli Naive Bayes validation grid search

## Purpose

Select the pixel binarization threshold and Laplace smoothing coefficient using only the fixed MNIST training/validation partition.

## Method

- The provided stratified split with seed `2024591037` supplies 54,000 training images and 6,000 validation images.
- The official 10,000-image MNIST test partition is not loaded or evaluated.
- Thresholds: `64, 96, 128, 160, 192`.
- Laplace coefficients: `0.01, 0.1, 0.5, 1.0, 2.0, 10.0`.
- For each threshold, the training and validation images are binarized once. The class counts and per-class pixel-on counts are then reused for all six alpha values.
- Validation accuracy selects the configuration. Macro precision, macro recall, macro F1, and the confusion matrix are retained for the selected configuration.

## Reproduction

Run from the repository root:

```powershell
python experiments/naive_bayes/validation_grid_search/run_validation_grid_search.py
```

The generated `metrics.json` contains all 30 configurations ranked by validation accuracy.

## Result

All 30 configurations completed successfully. The configuration selected by validation accuracy is:

```text
threshold = 64
alpha = 0.01
```

Its validation metrics are:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.836500 |
| Macro Precision | 0.837965 |
| Macro Recall | 0.833405 |
| Macro F1 | 0.834340 |

The closest alternative is `threshold=128, alpha=0.01`, with validation accuracy `0.836333`. The difference is one validation image out of 6,000, so the selected result is only slightly higher within this grid. This experiment records `threshold=64, alpha=0.01` as the current candidate; it has not been evaluated on the official test partition.

## Verification

The selected configuration was refitted through `NaiveBayesClassifier(alpha=0.01, threshold=64)` and reproduced validation accuracy `0.836500`. The project unit-test suite passed after the experiment.
