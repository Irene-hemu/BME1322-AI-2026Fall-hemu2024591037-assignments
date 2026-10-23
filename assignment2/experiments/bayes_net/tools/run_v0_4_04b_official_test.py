"""V0.4-04b: frozen official test evaluation (read the test set once).

The model configuration is already frozen in ``config.json``.  This script fits
the submission classes on the full 60,000 official training images and reports
the 10,000-image test metrics for both the V0.4 BN and the pixel Naive Bayes
baseline.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "assignment2-data" / "assignment2-data" / "mnist")]
from mnist_loader import load_mnist  # noqa: E402
from naive_bayes import NaiveBayesClassifier  # noqa: E402
from bayes_net import BayesNetClassifier  # noqa: E402

OUT = ROOT / "experiments" / "bayes_net" / "v0_4" / "04_final_model"
FIG = OUT / "figures"


def csvw(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> tuple[dict, np.ndarray, list[dict]]:
    cm = np.zeros((10, 10), dtype=int)
    for actual, predicted in zip(y, pred):
        cm[actual, predicted] += 1
    precision, recall, f1, class_rows = [], [], [], []
    for c in range(10):
        tp = cm[c, c]
        p = tp / (cm[:, c].sum() or 1)
        r = tp / (cm[c].sum() or 1)
        f = 2 * p * r / (p + r) if p + r else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(f)
        class_rows.append({"digit": c, "support": int(cm[c].sum()), "precision": p, "recall": r, "f1": f})
    metrics = {
        "accuracy": float(np.mean(pred == y)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "log_loss": float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-300, 1)))),
    }
    return metrics, cm, class_rows


def error_pairs(cm: np.ndarray) -> list[dict]:
    rows = []
    for actual in range(10):
        for predicted in range(10):
            if actual != predicted and cm[actual, predicted] > 0:
                rows.append({"actual": actual, "predicted": predicted, "count": int(cm[actual, predicted]),
                             "fraction_of_actual": float(cm[actual, predicted] / cm[actual].sum())})
    rows.sort(key=lambda row: row["count"], reverse=True)
    return rows


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    image = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            value = cm[i, j]
            ax.text(j, i, str(value), ha="center", va="center", fontsize=7,
                    color="white" if value > cm.max() * 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_errors(images: np.ndarray, y: np.ndarray, pred: np.ndarray, proba: np.ndarray, path: Path, count: int = 20) -> None:
    wrong = np.flatnonzero(pred != y)
    confidence = proba[wrong, pred[wrong]]
    order = np.argsort(-confidence)
    chosen = wrong[order][:count]
    fig, axes = plt.subplots(4, 5, figsize=(10, 8.2))
    for ax, index in zip(axes.ravel(), chosen):
        ax.imshow(images[index], cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(f"true {y[index]} → pred {pred[index]}\np={proba[index, pred[index]]:.2f}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Highest-confidence V0.4 test errors", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    config = json.loads((OUT / "config.json").read_text(encoding="utf-8"))
    assert config["status"] == "frozen_before_official_test"
    X_train, y_train, X_test, y_test = load_mnist(str(ROOT / "assignment2-data" / "assignment2-data" / "mnist"))

    rows, class_rows_all, pair_rows = [], [], []
    predictions = {}

    started = time.time()
    bn = BayesNetClassifier(alpha=config["smoothing_alpha"]).fit(X_train, y_train)
    bn_time = time.time() - started
    started = time.time()
    bn_pred = bn.predict(X_test)
    bn_proba = bn.predict_proba(X_test)
    bn_predict_time = time.time() - started
    bn_metrics, bn_cm, bn_classes = evaluate(y_test, bn_pred, bn_proba)
    rows.append({"model": "V0.4 Bayesian network", "fit_seconds": bn_time, "predict_seconds": bn_predict_time, **bn_metrics})
    predictions["bn"] = (bn_pred, bn_proba)
    for row in bn_classes:
        class_rows_all.append({"model": "BN", **row})
    for row in error_pairs(bn_cm):
        pair_rows.append({"model": "BN", **row})

    started = time.time()
    nb = NaiveBayesClassifier(alpha=1.0, threshold=128.0).fit(X_train, y_train)
    nb_time = time.time() - started
    started = time.time()
    nb_pred = nb.predict(X_test)
    nb_proba = nb.predict_proba(X_test)
    nb_predict_time = time.time() - started
    nb_metrics, nb_cm, nb_classes = evaluate(y_test, nb_pred, nb_proba)
    rows.append({"model": "Pixel Naive Bayes", "fit_seconds": nb_time, "predict_seconds": nb_predict_time, **nb_metrics})
    predictions["nb"] = (nb_pred, nb_proba)
    for row in nb_classes:
        class_rows_all.append({"model": "NB", **row})
    for row in error_pairs(nb_cm):
        pair_rows.append({"model": "NB", **row})

    csvw(OUT / "test_metrics.csv", rows)
    csvw(OUT / "test_class_metrics.csv", class_rows_all)
    csvw(OUT / "test_error_pairs.csv", pair_rows)
    np.savetxt(OUT / "test_confusion_bn.csv", bn_cm, delimiter=",", fmt="%d")
    np.savetxt(OUT / "test_confusion_nb.csv", nb_cm, delimiter=",", fmt="%d")
    np.savez_compressed(OUT / "test_predictions.npz", y=y_test, bn_pred=bn_pred, bn_proba=bn_proba,
                        nb_pred=nb_pred, nb_proba=nb_proba)
    plot_confusion(bn_cm, FIG / "test_confusion_bn.png", "V0.4 Bayesian network — test confusion")
    plot_confusion(nb_cm, FIG / "test_confusion_nb.png", "Pixel Naive Bayes — test confusion")
    plot_errors(X_test, y_test, bn_pred, bn_proba, FIG / "test_errors_bn.png")

    summary = {
        "status": "completed",
        "test_used_only_after_freeze": True,
        "reproduced_by_main_py": True,
        "metrics": rows,
        "bn_minus_nb_accuracy": bn_metrics["accuracy"] - nb_metrics["accuracy"],
        "bn_minus_nb_macro_f1": bn_metrics["macro_f1"] - nb_metrics["macro_f1"],
        "dominant_bn_errors": [row for row in error_pairs(bn_cm) if row["actual"] in (2, 3, 5)][:6],
        "config": config,
    }
    (OUT / "test_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
