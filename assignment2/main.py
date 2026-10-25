"""Assignment 2 entry point: train and evaluate both probabilistic classifiers.

Usage::

    python main.py                # full 60,000 / 10,000 evaluation
    python main.py --quick 3000   # small smoke test

The two submission-facing classes are imported from ``naive_bayes.py`` and
``bayes_net.py``.  Figures are written to ``figures/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# The course handout unpacks to assignment2-data/mnist; accept the zip's
# nested wrapper folder as a fallback for local checkouts.
_DATA_CANDIDATES = (
    ROOT / "assignment2-data" / "mnist",
    ROOT / "assignment2-data" / "assignment2-data" / "mnist",
)
DATA = next((p for p in _DATA_CANDIDATES if p.exists()), _DATA_CANDIDATES[0])
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(ROOT / "src"))

from mnist_loader import load_mnist  # noqa: E402
from naive_bayes import NaiveBayesClassifier  # noqa: E402
from bayes_net import BayesNetClassifier  # noqa: E402
from bayes_net_v0_5 import FEATURE_NAMES, extract_v05_continuous  # noqa: E402


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict:
    cm = np.zeros((10, 10), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        cm[actual, predicted] += 1
    precision, recall, f1 = [], [], []
    for c in range(10):
        tp = cm[c, c]
        p = tp / (cm[:, c].sum() or 1)
        r = tp / (cm[c].sum() or 1)
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return {
        "accuracy": float(np.mean(y_pred == y_true)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "log_loss": float(-np.mean(np.log(np.clip(proba[np.arange(len(y_true)), y_true], 1e-300, 1)))),
        "confusion": cm,
    }


def print_metrics(name: str, metrics: dict) -> None:
    print(
        f"{name:<28} accuracy={metrics['accuracy']:.4f}  "
        f"macro-P={metrics['macro_precision']:.4f}  macro-R={metrics['macro_recall']:.4f}  "
        f"macro-F1={metrics['macro_f1']:.4f}  log-loss={metrics['log_loss']:.4f}"
    )


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    image = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


PAIR_FEATURES = {
    (5, 3): ("waist_ratio", "upper_right_slope", "upper_left_bulge"),
    (3, 5): ("waist_ratio", "upper_right_slope", "lower_left_bulge"),
    (4, 9): ("largest_hole_centroid_y", "endpoint_bottom_share"),
    (9, 4): ("largest_hole_centroid_y", "endpoint_bottom_share"),
    (7, 9): ("upper_right_slope", "endpoint_mean_y"),
    (9, 7): ("upper_right_slope", "endpoint_mean_y"),
    (6, 0): ("left_vertical_coverage", "largest_hole_centroid_y"),
    (2, 8): ("largest_hole_centroid_y", "endpoint_bottom_share"),
}
SHORT = {
    "waist_ratio": "WR",
    "upper_right_slope": "URs",
    "upper_left_bulge": "UL",
    "lower_left_bulge": "LL",
    "largest_hole_centroid_y": "Hcy",
    "endpoint_bottom_share": "Ebs",
    "endpoint_mean_y": "Emy",
    "left_vertical_coverage": "Lvc",
}


def plot_reliability(y_true: np.ndarray, proba_nb: np.ndarray, proba_bn: np.ndarray,
                     path: Path) -> dict:
    """Reliability diagram: empirical accuracy per confidence bin, both models.

    Returns the expected calibration error (ECE) of each model over the same
    ten equal-width confidence bins.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = np.linspace(0.0, 1.0, 11)
    ece: dict[str, float] = {}
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1.0,
            label="perfect calibration")
    for proba, label, color in ((proba_nb, "Pixel Naive Bayes", "#8ea9c9"),
                                (proba_bn, "V0.5 Bayesian network", "#2c5f8a")):
        confidence = proba.max(axis=1)
        correct = (proba.argmax(axis=1) == y_true).astype(float)
        centers, accuracies, total = [], [], len(y_true)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = ((confidence >= lo) & (confidence < hi)) if hi < 1.0 \
                else ((confidence >= lo) & (confidence <= hi))
            if mask.sum() < 30:
                continue
            centers.append(0.5 * (lo + hi))
            accuracies.append(correct[mask].mean())
            ece[label] = ece.get(label, 0.0) + mask.sum() / total * abs(accuracies[-1] - centers[-1])
        ax.plot(centers, accuracies, marker="o", color=color, label=f"{label} (ECE {ece[label]:.3f})")
    ax.set_xlabel("predicted confidence (max class probability)")
    ax.set_ylabel("empirical accuracy")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Reliability — confidence vs accuracy")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return ece


def plot_errors(images: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray,
                features: np.ndarray, path: Path) -> None:
    """One representative error per confusion discussed in the report.

    For each directed pair the most confident error is selected and annotated
    with the continuous feature values that enter its decision.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name_index = {name: i for i, name in enumerate(FEATURE_NAMES)}
    chosen = []
    for pair in PAIR_FEATURES:
        a, b = pair
        wrong = np.flatnonzero((y_true == a) & (y_pred == b))
        if len(wrong) == 0:
            continue
        best = wrong[np.argmax(proba[wrong, b])]
        chosen.append((a, b, int(best)))
    if not chosen:
        return
    print("error gallery:",
          [(a, b, round(float(proba[i, b]), 3)) for a, b, i in chosen])

    # Each panel has a two-line title.  Give the rows enough vertical room so
    # the lower-row titles do not overlap the images above them in the report.
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 7.2))
    for ax, (a, b, index) in zip(axes.ravel(), chosen):
        ax.imshow(images[index], cmap="gray_r", vmin=0, vmax=255)
        values = "  ".join(
            f"{SHORT[n]}={features[index, name_index[n]]:.2f}"
            for n in PAIR_FEATURES[(a, b)]
        )
        p = float(proba[index, b])
        # float64 posteriors saturate at 1.0 beyond ~37 nat margins; show an
        # honest bound instead of a fake-looking 1.0000
        p_str = f"{p:.4f}" if p < 0.99995 else ">0.9999"
        ax.set_title(f"true {a} → pred {b}   p={p_str}\n{values}", fontsize=7.5, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Representative Bayesian-network misclassifications", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=4.0)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", type=int, default=0, help="use only the first N training/test images")
    parser.add_argument("--output", default="figures", help="directory for figures and main_results.json")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = load_mnist(str(DATA))
    if args.quick:
        X_train, y_train = X_train[:args.quick], y_train[:args.quick]
        X_test, y_test = X_test[:args.quick], y_test[:args.quick]

    print(f"train={X_train.shape}, test={X_test.shape}")
    nb = NaiveBayesClassifier(alpha=1.0, threshold=128.0).fit(X_train, y_train)
    nb_pred, nb_proba = nb.predict(X_test), nb.predict_proba(X_test)
    nb_metrics = evaluate(y_test, nb_pred, nb_proba)
    print_metrics("Pixel Naive Bayes", nb_metrics)

    bn = BayesNetClassifier(alpha=1.0).fit(X_train, y_train)
    bn_pred, bn_proba = bn.predict(X_test), bn.predict_proba(X_test)
    bn_metrics = evaluate(y_test, bn_pred, bn_proba)
    print_metrics("V0.5 Bayesian network", bn_metrics)

    figures = ROOT / args.output
    figures.mkdir(parents=True, exist_ok=True)
    plot_confusion(nb_metrics["confusion"], figures / "test_confusion_nb.png", "Pixel Naive Bayes — test confusion")
    plot_confusion(bn_metrics["confusion"], figures / "test_confusion_bn.png", "V0.5 Bayesian network — test confusion")
    bn_features = extract_v05_continuous(X_test)
    plot_errors(X_test, y_test, bn_pred, bn_proba, bn_features, figures / "test_errors_bn.png")
    ece = plot_reliability(y_test, nb_proba, bn_proba, figures / "reliability.png")

    summary = {
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "naive_bayes": {k: v for k, v in nb_metrics.items() if k != "confusion"},
        "bayesian_network": {k: v for k, v in bn_metrics.items() if k != "confusion"},
        "bn_minus_nb_accuracy": bn_metrics["accuracy"] - nb_metrics["accuracy"],
        "ece": ece,
    }
    (figures / "main_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
