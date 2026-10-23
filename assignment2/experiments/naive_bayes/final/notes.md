# Final official MNIST test evaluation

## Purpose

Evaluate the Bernoulli Naive Bayes configuration selected by validation search once on the official MNIST test partition.

## Fixed configuration

- `threshold=64`
- `alpha=0.01`

These values were selected using the fixed 6,000-image validation partition in `../validation_grid_search/`. The full official 60,000-image training partition is used for the final fit.

## Reproduction

Run from the repository root:

```powershell
python experiments/naive_bayes/final/run_test_evaluation.py
```

## Result

The configuration was fitted once on all 60,000 official training images and evaluated once on all 10,000 official test images.

| Metric | Value |
| --- | ---: |
| Accuracy | 0.844500 |
| Macro Precision | 0.845671 |
| Macro Recall | 0.841935 |
| Macro F1 | 0.842726 |

The most frequent directed confusions are `4 -> 9` (130 images), `5 -> 3` (114 images), `8 -> 3` (72 images), `9 -> 4` (68 images), and `7 -> 9` (65 images). The complete confusion matrix and per-class metrics are recorded in `metrics.json`.
