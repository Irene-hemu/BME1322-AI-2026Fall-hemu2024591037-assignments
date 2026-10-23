"""V0.5 stage 04: the single official test evaluation after freezing.

Prerequisites: ``03_final_model/config.json`` is marked
``frozen_before_official_test``.  This script fits on the full 60,000 official
training images and evaluates the 10,000 test images exactly once.  No
configuration is changed after seeing the test numbers.

Outputs: metrics, confusion matrix, per-class table, error gallery, error-pair
changes relative to V0.4, fitted cut points and a CPT support audit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from main import evaluate, plot_confusion, plot_errors  # noqa: E402
from bayes_net import BayesNetClassifier, DAG_PARENTS, FEATURE_NAMES  # noqa: E402

DATA = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
V04_SUMMARY = ROOT / "experiments" / "bayes_net" / "v0_4" / "04_final_model" / "test_summary.json"
V04_CONFUSION = ROOT / "experiments" / "bayes_net" / "v0_4" / "04_final_model" / "test_confusion_bn.csv"
CONFIG = ROOT / "experiments" / "bayes_net" / "v0_5" / "03_final_model" / "config.json"


def load_mnist():
    sys.path.insert(0, str(DATA))
    from mnist_loader import load_mnist as _load

    return _load(str(DATA))


def cpt_support(states: np.ndarray, y: np.ndarray) -> tuple[list[dict], dict]:
    rows = []
    zero_class = 0
    low_class = 0
    zero_cells = 0
    total_cells = 0
    for j in range(len(FEATURE_NAMES)):
        parents = DAG_PARENTS.get(j, [])
        parent = parents[0] if parents else None
        parent_k = int(states[:, parent].max() + 1) if parent is not None else 1
        child_k = int(states[:, j].max() + 1)
        parent_states = states[:, parent] if parent is not None else np.zeros(len(y), dtype=np.int64)
        counts = np.bincount((y * parent_k + parent_states) * child_k + states[:, j],
                             minlength=10 * parent_k * child_k).reshape(10, parent_k, child_k)
        for p in range(parent_k):
            class_counts = counts[:, p, :].sum(axis=1)
            condition_total = int(class_counts.sum())
            zero_class += int(np.sum(class_counts == 0))
            low_class += int(np.sum((class_counts > 0) & (class_counts < 5)))
            zero_cells += int(np.sum(counts[:, p, :] == 0))
            total_cells += counts[:, p, :].size
            rows.append({
                "feature": FEATURE_NAMES[j],
                "parent": "-" if parent is None else FEATURE_NAMES[parent],
                "parent_state": p,
                "parent_states": parent_k,
                "child_states": child_k,
                "condition_total": condition_total,
                "class_counts": json.dumps([int(v) for v in class_counts]),
                "zero_support_classes": int(np.sum(class_counts == 0)),
                "low_support_classes_lt5": int(np.sum((class_counts > 0) & (class_counts < 5))),
                "zero_child_cells": int(np.sum(counts[:, p, :] == 0)),
            })
    return rows, {"conditions": len(rows), "zero_support_classes": zero_class,
                  "low_support_classes_lt5": low_class,
                  "zero_child_cells": zero_cells, "child_cells": total_cells}


def main() -> None:
    (HERE / "figures").mkdir(parents=True, exist_ok=True)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if config.get("status") != "frozen_before_official_test":
        raise RuntimeError("configuration must be frozen before the test evaluation")
    X_train, y_train, X_test, y_test = load_mnist()
    if y_train is None:
        raise RuntimeError("MNIST loader returned no labels")
    print(f"train={X_train.shape} test={X_test.shape}", flush=True)

    clf = BayesNetClassifier(
        alpha=config["smoothing"]["alpha"],
        max_states=config["discretization"]["max_states"],
        backoff=config["smoothing"]["backoff"],
    ).fit(X_train, y_train)
    pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    metrics = evaluate(y_test, pred, proba)
    accuracy = metrics["accuracy"]
    print(f"accuracy={accuracy:.4f} macro-F1={metrics['macro_f1']:.4f} "
          f"log-loss={metrics['log_loss']:.4f}", flush=True)

    confusion = metrics.pop("confusion")
    np.savetxt(HERE / "test_confusion_bn.csv", confusion, fmt="%d", delimiter=",")
    with open(HERE / "test_metrics.csv", "w", encoding="utf-8") as handle:
        handle.write("metric,value\n")
        for key, value in metrics.items():
            handle.write(f"{key},{value}\n")

    rows = []
    for c in range(10):
        tp = confusion[c, c]
        precision = tp / (confusion[:, c].sum() or 1)
        recall = tp / (confusion[c, :].sum() or 1)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"class": c, "precision": precision, "recall": recall, "f1": f1,
                     "support": int(confusion[c, :].sum())})
    with open(HERE / "test_class_metrics.csv", "w", encoding="utf-8") as handle:
        handle.write("class,precision,recall,f1,support\n")
        for row in rows:
            handle.write(f"{row['class']},{row['precision']},{row['recall']},{row['f1']},{row['support']}\n")

    v04_pred = None
    if V04_SUMMARY.exists() and V04_CONFUSION.exists():
        v04_confusion = np.loadtxt(V04_CONFUSION, delimiter=",")
        pair_rows = []
        for actual in range(10):
            for predicted in range(10):
                if actual == predicted:
                    continue
                old = int(v04_confusion[actual, predicted])
                new = int(confusion[actual, predicted])
                if old >= 20 or new >= 20:
                    pair_rows.append({"actual": actual, "predicted": predicted,
                                      "v04": old, "v05": new, "change": new - old})
        pair_rows.sort(key=lambda row: -abs(row["change"]))
        with open(HERE / "test_error_pairs.csv", "w", encoding="utf-8") as handle:
            handle.write("actual,predicted,v04,v05,change\n")
            for row in pair_rows:
                handle.write(",".join(str(row[key]) for key in row) + "\n")
        v04 = json.loads(V04_SUMMARY.read_text(encoding="utf-8"))["metrics"][0]
    else:
        pair_rows = []
        v04 = None

    states = clf.extract_features(X_train)
    support_rows, support_summary = cpt_support(states, y_train)
    with open(HERE / "final_cpt_support.csv", "w", encoding="utf-8") as handle:
        fields = list(support_rows[0])
        handle.write(",".join(fields) + "\n")
        for row in support_rows:
            handle.write(",".join(str(row[key]) for key in fields) + "\n")
    with open(HERE / "final_feature_states.csv", "w", encoding="utf-8") as handle:
        handle.write("feature,cutpoints,state_counts,observed_states\n")
        for j, name in enumerate(FEATURE_NAMES):
            cuts = clf.discretizer_.cutpoints_[j].tolist()
            counts = np.bincount(states[:, j]).tolist()
            handle.write(f"{name},\"{json.dumps(cuts)}\",\"{json.dumps(counts)}\",{clf.discretizer_.state_counts_[j]}\n")

    plot_confusion(confusion, HERE / "figures" / "test_confusion_bn.png",
                   "V0.5 Bayesian network — test confusion")
    plot_errors(X_test, y_test, pred, proba, HERE / "figures" / "test_errors_bn.png")

    summary = {
        "status": "completed",
        "config": config,
        "test_used_only_after_freeze": True,
        "metrics": {"accuracy": accuracy, "macro_f1": metrics["macro_f1"],
                    "log_loss": metrics["log_loss"]},
        "v04_reference": v04,
        "v05_minus_v04_accuracy": float(accuracy - v04["accuracy"]) if v04 else None,
        "dominant_errors": sorted(
            ({"actual": actual, "predicted": predicted, "count": int(confusion[actual, predicted])}
             for actual in range(10) for predicted in range(10) if actual != predicted),
            key=lambda row: -row["count"],
        )[:10],
        "error_pair_changes": pair_rows,
        "cpt_support": support_summary,
        "class_metrics": rows,
        "official_test_used": False,
    }
    with open(HERE / "test_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary["cpt_support"], indent=2))
    print("\ntop errors:", summary["dominant_errors"][:6])
    print("\nerror-pair changes:", pair_rows[:12])


if __name__ == "__main__":
    main()
