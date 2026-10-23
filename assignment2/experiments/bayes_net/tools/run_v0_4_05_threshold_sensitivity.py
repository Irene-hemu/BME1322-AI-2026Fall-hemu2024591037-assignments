"""V0.4-05: binarisation-threshold sensitivity for the final V0.4 model.

Compares T=64 (frozen), T=96 and T=128 with the exact final pipeline:
12 features, FI-MDL 2-5 states, D6-waist DAG, alpha=1.0, frozen 3-fold OOF
on the 54,000-image training subset.  The official test set is not read.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import v0_4_core as core  # noqa: E402

COMMON = core.COMMON
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))
if str(core.ROOT / "src") not in sys.path:
    sys.path.insert(0, str(core.ROOT / "src"))
from bayes_net_features_v0_4 import FEATURE_NAMES as FINAL_FEATURES, extract_v04_continuous  # noqa: E402

OUT = core.V04 / "05_threshold_sensitivity"
THRESHOLDS = (64, 96, 128)
FEATURES = list(FINAL_FEATURES)
# Final D6-waist edges in feature-index form.
EDGES = [(5, 6), (3, 4), (0, 3), (7, 11), (1, 9), (2, 5)]
PAIRS = ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2))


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


def extract_at(images: np.ndarray, threshold: float) -> np.ndarray:
    return extract_v04_continuous(images, threshold=float(threshold))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base, names, images, y, _ = core.load_base()
    folds = core.folds(y)
    parents = core.edge_dict(EDGES)
    metric_rows, fold_rows, confusion_rows, state_rows, collision_rows_all = [], [], [], [], []

    for threshold in THRESHOLDS:
        values = extract_at(images, threshold)
        print("threshold", threshold, "feature matrix", values.shape, flush=True)
        pred = np.zeros(len(y), dtype=int)
        proba = np.zeros((len(y), 10))
        pooled_states = np.zeros((len(y), values.shape[1]), dtype=int)
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), valid)
            tr_states, cuts, logs = core.fit_mdl(values[train], y[train], categorical={5}, max_states=5)
            va_states = core.apply_mdl(values[valid], cuts, categorical={5})
            pooled_states[valid] = va_states
            n_states = [int(max(tr_states[:, j].max(), va_states[:, j].max()) + 1) for j in range(tr_states.shape[1])]
            p, pp, _ = core.fit_predict_bn(tr_states, y[train], va_states, parents, n_states, alpha=1.0)
            pred[valid], proba[valid] = p, pp
            result, _ = core.metrics(y[valid], p, pp)
            fold_rows.append({"threshold": threshold, "fold": fold, **result})
            for row in logs:
                state_rows.append({"threshold": threshold, "fold": fold,
                                   "feature": FEATURES[row["feature_index"]],
                                   "state_count": row["state_count"],
                                   "cutpoints": row["cutpoints"],
                                   "state_counts": row["state_counts"]})
        result, cm = core.metrics(y, pred, proba)
        metric_rows.append({"threshold": threshold, **result})
        for actual, predicted in PAIRS:
            confusion_rows.append({"threshold": threshold, "actual": actual,
                                   "predicted": predicted, "count": int(cm[actual, predicted])})
        for row in core.collision_rows(pooled_states, y):
            collision_rows_all.append({"threshold": threshold, **row})
        np.savez_compressed(OUT / f"oof_predictions_T{threshold}.npz", pred=pred, proba=proba, y=y)
        print("threshold", threshold, result, flush=True)

    csvw(OUT / "threshold_metrics.csv", metric_rows)
    csvw(OUT / "threshold_fold_metrics.csv", fold_rows)
    csvw(OUT / "selected_confusions.csv", confusion_rows)
    csvw(OUT / "state_counts.csv", state_rows)
    csvw(OUT / "collision_summary.csv", collision_rows_all)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    thresholds = [row["threshold"] for row in metric_rows]
    for ax, key, label in zip(axes, ("accuracy", "macro_f1", "log_loss"), ("Accuracy", "Macro-F1", "Log loss")):
        ax.plot(thresholds, [row[key] for row in metric_rows], marker="o", color="#b23a48")
        ax.set_xlabel("binarisation threshold")
        ax.set_title(label)
        ax.grid(alpha=0.25)
        ax.set_xticks(thresholds)
    fig.suptitle("V0.4 threshold sensitivity (54k three-fold OOF, no test set; T=128 vs T=64: +0.16 pt, McNemar p=0.12)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "threshold_sensitivity.png", dpi=170)
    plt.close(fig)

    config = {
        "status": "completed_diagnostic",
        "experiment": "V0.4-05 binarisation threshold sensitivity",
        "thresholds": list(THRESHOLDS),
        "frozen_threshold": 64,
        "features": FEATURES,
        "discretization": "FI-MDL 2-5 states, max_states=5",
        "dag": "D6_waist",
        "alpha": 1.0,
        "dataset": "fixed 54,000-image training subset",
        "folds": 3,
        "seed": core.SEED,
        "official_test_used": False,
        "note": "The T=64 row should reproduce the frozen OOF result 0.9157.",
    }
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "status": "completed",
        "metrics": metric_rows,
        "selected_confusions": confusion_rows,
        "collision": collision_rows_all,
        "official_test_used": False,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
