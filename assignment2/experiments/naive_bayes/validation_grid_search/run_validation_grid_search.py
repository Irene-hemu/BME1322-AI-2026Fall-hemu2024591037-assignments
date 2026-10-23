"""Run a validation-only hyperparameter search for Bernoulli Naive Bayes.

The official MNIST test partition is deliberately not loaded.  For every
threshold, the script binarizes the training and validation partitions once,
then reuses the sufficient statistics for all alpha values.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
MNIST_DIR = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
OUTPUT_DIR = Path(__file__).resolve().parent
THRESHOLDS = (64, 96, 128, 160, 192)
ALPHAS = (0.01, 0.1, 0.5, 1.0, 2.0, 10.0)


def load_training_and_validation() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load only the fixed training and validation partitions."""
    loader_path = MNIST_DIR / "mnist_loader.py"
    spec = importlib.util.spec_from_file_location("mnist_loader", loader_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load MNIST reader from {loader_path}")
    loader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loader
    spec.loader.exec_module(loader)
    X_train, y_train, X_val, y_val, _, _ = loader.load_mnist_with_validation(MNIST_DIR)
    return X_train.reshape(len(X_train), -1), y_train, X_val.reshape(len(X_val), -1), y_val


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> dict[str, object]:
    """Compute the required multiclass metrics without external ML packages."""
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    index = {int(label): position for position, label in enumerate(classes)}
    np.add.at(confusion, (np.vectorize(index.__getitem__)(y_true), np.vectorize(index.__getitem__)(y_pred)), 1)

    true_positive = np.diag(confusion).astype(np.float64)
    precision = np.divide(
        true_positive,
        confusion.sum(axis=0),
        out=np.zeros(len(classes), dtype=np.float64),
        where=confusion.sum(axis=0) != 0,
    )
    recall = np.divide(
        true_positive,
        confusion.sum(axis=1),
        out=np.zeros(len(classes), dtype=np.float64),
        where=confusion.sum(axis=1) != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(len(classes), dtype=np.float64),
        where=(precision + recall) != 0,
    )
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "confusion_matrix": confusion.tolist(),
    }


def score_threshold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    threshold: int,
) -> list[dict[str, object]]:
    """Reuse a threshold's sufficient statistics across all alpha values."""
    X_train_binary = (X_train > threshold).astype(np.float64)
    X_val_binary = (X_val > threshold).astype(np.float64)
    classes, encoded_y = np.unique(y_train, return_inverse=True)
    class_counts = np.bincount(encoded_y, minlength=len(classes)).astype(np.float64)
    feature_counts = np.zeros((len(classes), X_train_binary.shape[1]), dtype=np.float64)
    np.add.at(feature_counts, encoded_y, X_train_binary)

    results: list[dict[str, object]] = []
    for alpha in ALPHAS:
        class_log_prior = np.log((class_counts + alpha) / (len(y_train) + alpha * len(classes)))
        feature_prob = (feature_counts + alpha) / (class_counts[:, None] + 2.0 * alpha)
        scores = (
            X_val_binary @ np.log(feature_prob).T
            + (1.0 - X_val_binary) @ np.log1p(-feature_prob).T
            + class_log_prior
        )
        prediction = classes[np.argmax(scores, axis=1)]
        metrics = compute_metrics(y_val, prediction, classes)
        results.append({"threshold": threshold, "alpha": alpha, **metrics})
    return results


def main() -> None:
    X_train, y_train, X_val, y_val = load_training_and_validation()
    results = [result for threshold in THRESHOLDS for result in score_threshold(X_train, y_train, X_val, y_val, threshold)]
    results.sort(key=lambda item: (-float(item["accuracy"]), int(item["threshold"]), float(item["alpha"])))
    best = results[0]
    output = {
        "experiment": "Bernoulli Naive Bayes validation grid search",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data": {
            "source": "official MNIST training split only",
            "training_samples": int(len(y_train)),
            "validation_samples": int(len(y_val)),
            "official_test_samples_loaded": 0,
        },
        "search": {"thresholds": list(THRESHOLDS), "alphas": list(ALPHAS), "combinations": len(results)},
        "best_configuration": best,
        "results_ranked_by_validation_accuracy": results,
    }
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Best validation configuration: threshold={best['threshold']}, alpha={best['alpha']}")
    print(f"Validation accuracy: {best['accuracy']:.6f}")


if __name__ == "__main__":
    main()
