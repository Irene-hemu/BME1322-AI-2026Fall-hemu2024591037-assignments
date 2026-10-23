"""Show training examples for which thresholds 64 and 128 disagree most."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MNIST_DIR = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = OUTPUT_DIR / "visualizations" / "threshold_64_128_extreme_training_examples.png"
SELECTION_PATH = OUTPUT_DIR / "threshold_64_128_training_disagreements.json"
ALPHA = 0.01
EXAMPLES_PER_DIRECTION = 3

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from naive_bayes import NaiveBayesClassifier


def load_training_partition() -> tuple[np.ndarray, np.ndarray]:
    loader_path = MNIST_DIR / "mnist_loader.py"
    spec = importlib.util.spec_from_file_location("mnist_loader_for_threshold_examples", loader_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load MNIST reader from {loader_path}")
    loader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loader
    spec.loader.exec_module(loader)
    X_train, y_train, _, _, _, _ = loader.load_mnist_with_validation(MNIST_DIR)
    return X_train, y_train


def true_class_margin(model: NaiveBayesClassifier, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log-score of the true class minus the strongest competing class score."""
    scores = model._joint_log_likelihood(X)
    true_columns = np.searchsorted(model.classes_, y)
    true_scores = scores[np.arange(len(y)), true_columns]
    competing_scores = scores.copy()
    competing_scores[np.arange(len(y)), true_columns] = -np.inf
    return true_scores - np.max(competing_scores, axis=1)


def pick_indices(mask: np.ndarray, ranking: np.ndarray) -> np.ndarray:
    candidates = np.flatnonzero(mask)
    return candidates[np.argsort(ranking[candidates])[::-1][:EXAMPLES_PER_DIRECTION]]


def main() -> None:
    X_train, y_train = load_training_partition()
    model_64 = NaiveBayesClassifier(alpha=ALPHA, threshold=64).fit(X_train, y_train)
    model_128 = NaiveBayesClassifier(alpha=ALPHA, threshold=128).fit(X_train, y_train)
    prediction_64 = model_64.predict(X_train)
    prediction_128 = model_128.predict(X_train)
    margin_64 = true_class_margin(model_64, X_train, y_train)
    margin_128 = true_class_margin(model_128, X_train, y_train)

    wins_64 = (prediction_64 == y_train) & (prediction_128 != y_train)
    wins_128 = (prediction_128 == y_train) & (prediction_64 != y_train)
    selected_64 = pick_indices(wins_64, margin_64 - margin_128)
    selected_128 = pick_indices(wins_128, margin_128 - margin_64)
    selected = [("64 stronger", index) for index in selected_64] + [("128 stronger", index) for index in selected_128]

    figure, axes = plt.subplots(len(selected), 3, figsize=(7.1, 12.2), constrained_layout=True)
    for row, (direction, index) in enumerate(selected):
        image = X_train[index]
        panels = (image, image > 64, image > 128)
        labels = (
            f"Original\ntrue={y_train[index]}",
            f"Threshold 64\npred={prediction_64[index]}; margin={margin_64[index]:.1f}",
            f"Threshold 128\npred={prediction_128[index]}; margin={margin_128[index]:.1f}",
        )
        for column, (panel, label) in enumerate(zip(panels, labels)):
            axes[row, column].imshow(panel, cmap="gray", vmin=0, vmax=255 if column == 0 else 1)
            axes[row, column].set_title(label, fontsize=9)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        axes[row, 0].set_ylabel(direction, fontsize=10, fontweight="bold")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)

    record = {
        "partition": "fixed 54,000-image training partition",
        "alpha": ALPHA,
        "threshold_64_training_accuracy": float(np.mean(prediction_64 == y_train)),
        "threshold_128_training_accuracy": float(np.mean(prediction_128 == y_train)),
        "threshold_64_correct_threshold_128_wrong": int(np.sum(wins_64)),
        "threshold_128_correct_threshold_64_wrong": int(np.sum(wins_128)),
        "examples": [
            {
                "selection": direction,
                "training_index": int(index),
                "true_label": int(y_train[index]),
                "prediction_threshold_64": int(prediction_64[index]),
                "prediction_threshold_128": int(prediction_128[index]),
                "true_class_margin_threshold_64": float(margin_64[index]),
                "true_class_margin_threshold_128": float(margin_128[index]),
            }
            for direction, index in selected
        ],
    }
    with SELECTION_PATH.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(OUTPUT_PATH)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
