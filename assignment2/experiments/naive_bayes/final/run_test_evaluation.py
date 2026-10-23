"""Evaluate the validation-selected Bernoulli Naive Bayes configuration once."""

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
ALPHA = 0.01
THRESHOLD = 64

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naive_bayes import NaiveBayesClassifier


def load_official_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the complete official train and test partitions."""
    loader_path = MNIST_DIR / "mnist_loader.py"
    spec = importlib.util.spec_from_file_location("mnist_loader_for_final_evaluation", loader_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load MNIST reader from {loader_path}")
    loader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loader
    spec.loader.exec_module(loader)
    return loader.load_mnist(MNIST_DIR)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> dict[str, object]:
    """Compute assignment metrics without external machine-learning packages."""
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    class_to_index = {int(label): position for position, label in enumerate(classes)}
    true_index = np.fromiter((class_to_index[int(label)] for label in y_true), dtype=np.intp, count=len(y_true))
    predicted_index = np.fromiter((class_to_index[int(label)] for label in y_pred), dtype=np.intp, count=len(y_pred))
    np.add.at(confusion, (true_index, predicted_index), 1)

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
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


def main() -> None:
    X_train, y_train, X_test, y_test = load_official_mnist()
    classifier = NaiveBayesClassifier(alpha=ALPHA, threshold=THRESHOLD).fit(X_train, y_train)
    prediction = classifier.predict(X_test)
    metrics = compute_metrics(y_test, prediction, classifier.classes_)
    result = {
        "experiment": "final official MNIST test evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "Bernoulli Naive Bayes",
        "selected_from_validation_grid_search": {"threshold": THRESHOLD, "alpha": ALPHA},
        "training_partition": "complete official MNIST training partition",
        "training_samples": int(len(y_train)),
        "test_partition": "complete official MNIST test partition",
        "test_samples": int(len(y_test)),
        "class_order": classifier.classes_.tolist(),
        **metrics,
    }
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Test accuracy: {metrics['accuracy']:.6f}")
    print(f"Macro F1: {metrics['macro_f1']:.6f}")


if __name__ == "__main__":
    main()
