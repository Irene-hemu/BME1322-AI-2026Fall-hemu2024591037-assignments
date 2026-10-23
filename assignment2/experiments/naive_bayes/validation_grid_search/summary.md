# Validation grid-search summary

The 30 Bernoulli Naive Bayes configurations were selected solely with the fixed 6,000-image validation partition. The official MNIST test partition was not loaded.

| Rank | Threshold | Alpha | Validation Accuracy | Macro F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 0.01 | 0.836500 | 0.834340 |
| 2 | 128 | 0.01 | 0.836333 | 0.834421 |
| 3 | 64 | 0.1 | 0.836167 | 0.834007 |
| 4 | 96 | 0.01 | 0.836167 | 0.834150 |
| 5 | 128 | 0.1 | 0.836167 | 0.834280 |
| 6 | 96 | 1.0 | 0.836000 | 0.834006 |
| 7 | 64 | 0.5 | 0.835833 | 0.833661 |
| 8 | 64 | 1.0 | 0.835833 | 0.833662 |
| 9 | 96 | 0.1 | 0.835833 | 0.833826 |
| 10 | 96 | 0.5 | 0.835833 | 0.833832 |

The selected candidate is `threshold=64, alpha=0.01`, because it has the highest validation accuracy. The complete ranked list, macro metrics, and the selected configuration's confusion matrix are stored in `metrics.json`.

No visualization was created, as the experiment was specified as a numerical validation search.
