"""V0.5 stage 03b: fixed-configuration three-fold OOF and error analysis.

This reuses the 61-column development matrix and the frozen
``03_final_model/config.json``.  The 12 features and six edges are fixed by
hand before evaluation, so the OOF is a development estimate of one
configuration.  The official test set is not read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
TOOLS = ROOT / "experiments" / "bayes_net" / "tools"
for path in (TOOLS,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from v0_4_core import apply_mdl, folds, metrics  # noqa: E402
from v0_5_core import edge_dict, fit_mdl_merge, fit_predict_bn_v05  # noqa: E402

V04_OOF = ROOT / "experiments" / "bayes_net" / "v0_4" / "04_final_model" / "oof_predictions_final_module.npz"


def load_matrix():
    base = np.load(
        ROOT / "experiments" / "bayes_net" / "v0_4" / "02_feature_study" / "feature_matrix_v0_4_ext.npz",
        allow_pickle=True,
    )
    new = np.load(
        ROOT / "experiments" / "bayes_net" / "v0_5" / "01_feature_diagnostics" / "feature_matrix_v0_5_ext.npz",
        allow_pickle=True,
    )
    values = np.concatenate([base["values"], new["new_values"]], axis=1)
    names = [str(x) for x in base["feature_names"]] + [str(x) for x in new["new_feature_names"]]
    return values, base["labels"].astype(np.int64), names


def main() -> None:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    features = config["features"]
    edges = config["dag"]["edges"]
    alpha = config["smoothing"]["alpha"]
    backoff = config["smoothing"]["backoff"]
    max_states = config["discretization"]["max_states"]
    values, y, names = load_matrix()
    index = [names.index(name) for name in features]
    selected = values[:, index]
    local_edges = [(features.index(parent), features.index(child)) for parent, child in edges]
    parts = folds(y)

    pooled_pred = np.zeros(len(y), dtype=np.int64)
    pooled_proba = np.zeros((len(y), 10), dtype=np.float64)
    pooled_pred_d0 = np.zeros(len(y), dtype=np.int64)
    fold_rows = []
    for fold, valid in enumerate(parts):
        train = np.setdiff1d(np.arange(len(y)), valid)
        train_states, cuts, _ = fit_mdl_merge(selected[train], y[train], set(), max_states, 0.0)
        valid_states = apply_mdl(selected[valid], cuts, set())
        n_states = [int(max(train_states[:, j].max(), valid_states[:, j].max()) + 1)
                    for j in range(len(features))]
        pred, proba, _ = fit_predict_bn_v05(
            train_states, y[train], valid_states, edge_dict(local_edges), n_states,
            alpha=alpha, backoff=backoff,
        )
        pred_d0, _, _ = fit_predict_bn_v05(
            train_states, y[train], valid_states, {}, n_states,
            alpha=alpha, backoff=backoff,
        )
        pooled_pred[valid] = pred
        pooled_proba[valid] = proba
        pooled_pred_d0[valid] = pred_d0
        m, _ = metrics(y[valid], pred, proba)
        fold_rows.append({"fold": fold, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                          "log_loss": m["log_loss"],
                          "accuracy_d0": float(np.mean(pred_d0 == y[valid]))})
        print(f"fold {fold}: acc={m['accuracy']:.4f} f1={m['macro_f1']:.4f} "
              f"logloss={m['log_loss']:.4f} D0={fold_rows[-1]['accuracy_d0']:.4f}", flush=True)

    pooled, confusion = metrics(y, pooled_pred, pooled_proba)
    print("frozen-config OOF (optimistic):", json.dumps(pooled, indent=2))

    v04 = np.load(V04_OOF, allow_pickle=True)
    v04_pred, v04_y = v04["pred"], v04["y"]
    if not np.array_equal(v04_y, y):
        raise RuntimeError("V0.4 OOF labels do not align")
    both_wrong = int(np.sum((v04_pred != y) & (pooled_pred != y)))
    v05_only = int(np.sum((v04_pred != y) & (pooled_pred == y)))
    v04_only = int(np.sum((v04_pred == y) & (pooled_pred != y)))
    chi2 = (abs(v05_only - v04_only) - 1.0) ** 2 / (v05_only + v04_only) if v05_only + v04_only else 0.0

    pairs = [(2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2),
             (4, 7), (7, 4), (4, 9), (9, 4), (7, 9), (9, 7),
             (8, 9), (9, 8), (2, 8), (8, 2)]
    pair_rows = []
    for actual, predicted in pairs:
        old = int(v04["pred"][(v04_y == actual) & (v04["pred"] == predicted)].size)
        new_count = int(pooled_pred[(y == actual) & (pooled_pred == predicted)].size)
        pair_rows.append({"actual": actual, "predicted": predicted, "v04": old, "v05": new_count,
                          "change": new_count - old})

    np.savez_compressed(HERE / "oof_predictions.npz", pred=pooled_pred, proba=pooled_proba,
                        pred_d0=pooled_pred_d0, y=y)
    with open(HERE / "oof_fold_metrics.csv", "w", encoding="utf-8") as handle:
        handle.write(",".join(fold_rows[0].keys()) + "\n")
        for row in fold_rows:
            handle.write(",".join(str(row[key]) for key in row) + "\n")
    with open(HERE / "oof_confusion.csv", "w", encoding="utf-8") as handle:
        handle.write("actual,predicted,count\n")
        for actual in range(10):
            for predicted in range(10):
                if confusion[actual, predicted]:
                    handle.write(f"{actual},{predicted},{confusion[actual, predicted]}\n")
    with open(HERE / "error_pairs.csv", "w", encoding="utf-8") as handle:
        handle.write("actual,predicted,v04,v05,change\n")
        for row in pair_rows:
            handle.write(",".join(str(row[key]) for key in row) + "\n")

    summary = {
        "status": "completed",
        "protocol": "fixed hand-designed features and DAG; 3-fold OOF on the 54k development subset",
        "oof_reference": config["oof_reference"],
        "oof": pooled,
        "folds": fold_rows,
        "d0_oof": metrics(y, pooled_pred_d0, np.full((len(y), 10), 0.1))[0]["accuracy"],
        "v05_minus_v04_accuracy": float(pooled["accuracy"] - np.mean(v04_pred == v04_y)),
        "mcnemar_vs_v04": {"v05_only_correct": v05_only, "v04_only_correct": v04_only,
                           "both_wrong": both_wrong, "chi2": float(chi2)},
        "error_pairs": pair_rows,
        "official_test_used": False,
    }
    with open(HERE / "oof_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary["mcnemar_vs_v04"], indent=2))
    print("error pair changes:")
    for row in pair_rows:
        print(f"  {row['actual']}->{row['predicted']}: {row['v04']} -> {row['v05']} ({row['change']:+d})")


if __name__ == "__main__":
    main()
