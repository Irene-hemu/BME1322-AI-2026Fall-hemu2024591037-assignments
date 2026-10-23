"""V0.5 stage 02: semantic DAG analysis and fixed-configuration OOF.

The DAG is **hand-designed from feature logic**, not learned.  This stage does
not search over edge sets.  It does three things:

1. documents the semantic reason for each of the six hand-designed edges;
2. reports conditional mutual information (CMI) on training folds as
   *supporting evidence* for those edges, not used to choose edges;
3. evaluates the fixed 12-feature, six-edge model with the frozen 3-fold OOF
   and compares it with the same features and no edges (D0).

The official 10k test set is not read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
TOOLS = ROOT / "experiments" / "bayes_net" / "tools"
SRC = ROOT / "src"
for path in (TOOLS, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from v0_4_core import apply_mdl, conditional_mi, folds, metrics  # noqa: E402
from v0_5_core import edge_dict, fit_mdl_merge, fit_predict_bn_v05  # noqa: E402
from bayes_net_v0_5 import DAG_EDGES, FEATURE_NAMES  # noqa: E402

V04_MATRIX = ROOT / "experiments" / "bayes_net" / "v0_4" / "02_feature_study" / "feature_matrix_v0_4_ext.npz"
V05_MATRIX = ROOT / "experiments" / "bayes_net" / "v0_5" / "01_feature_diagnostics" / "feature_matrix_v0_5_ext.npz"
V04_OOF = ROOT / "experiments" / "bayes_net" / "v0_4" / "04_final_model" / "oof_predictions_final_module.npz"

EDGE_RATIONALE = {
    ("largest_hole_centroid_y", "endpoint_bottom_share"):
        "A high loop (9) implies the lower endpoint is a tail; a middle/small hole (4) "
        "implies free bottom strokes. Hole position changes how the endpoint distribution reads.",
    ("upper_left_bulge", "waist_ratio"):
        "The upper-left indentation of a 3 versus the upper-left contour of a 5 changes the "
        "expected middle-band width.",
    ("left_vertical_coverage", "lower_right_bulge"):
        "A continuous left stroke (0, 6, 8) constrains the lower-right contour differently from "
        "an open left side (3, 5, 7).",
    ("left_vertical_coverage", "horizontal_runs_bottom"):
        "Left-side continuity changes how many foreground runs a bottom scan crosses.",
    ("vertical_runs_middle", "largest_hole_centroid_y"):
        "Central vertical continuity determines whether an upper-half loop can close.",
    ("waist_ratio", "lower_left_bulge"):
        "The waist narrowing of a 3 versus a 5 changes the lower-left boundary.",
}


def load_matrix():
    base = np.load(V04_MATRIX, allow_pickle=True)
    new = np.load(V05_MATRIX, allow_pickle=True)
    values = np.concatenate([base["values"], new["new_values"]], axis=1)
    names = [str(x) for x in base["feature_names"]] + [str(x) for x in new["new_feature_names"]]
    labels = base["labels"].astype(np.int64)
    if not np.array_equal(labels, new["labels"]):
        raise RuntimeError("feature matrices are not row-aligned")
    return values, labels, names


def main() -> None:
    values, y, names = load_matrix()
    index = [names.index(name) for name in FEATURE_NAMES]
    selected = values[:, index]
    local_edges = [(FEATURE_NAMES.index(parent), FEATURE_NAMES.index(child))
                   for parent, child in DAG_EDGES]
    parts = folds(y)

    pooled_pred = np.zeros(len(y), dtype=np.int64)
    pooled_proba = np.zeros((len(y), 10), dtype=np.float64)
    pooled_pred_d0 = np.zeros(len(y), dtype=np.int64)
    pooled_proba_d0 = np.zeros((len(y), 10), dtype=np.float64)
    fold_rows = []
    cmi_by_fold: list[dict[str, float]] = []

    for fold, valid in enumerate(parts):
        train = np.setdiff1d(np.arange(len(y)), valid)
        train_states, cuts, logs = fit_mdl_merge(selected[train], y[train], set(), 5, 0.0)
        valid_states = apply_mdl(selected[valid], cuts, set())
        n_states = [int(max(train_states[:, j].max(), valid_states[:, j].max()) + 1)
                    for j in range(len(FEATURE_NAMES))]
        pred, proba, _ = fit_predict_bn_v05(
            train_states, y[train], valid_states, edge_dict(local_edges), n_states,
            alpha=1.0, backoff=0.0,
        )
        pred_d0, proba_d0, _ = fit_predict_bn_v05(
            train_states, y[train], valid_states, {}, n_states,
            alpha=1.0, backoff=0.0,
        )
        pooled_pred[valid] = pred
        pooled_proba[valid] = proba
        pooled_pred_d0[valid] = pred_d0
        pooled_proba_d0[valid] = proba_d0
        m, _ = metrics(y[valid], pred, proba)
        m0, _ = metrics(y[valid], pred_d0, proba_d0)
        fold_rows.append({
            "fold": fold,
            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "log_loss": m["log_loss"],
            "accuracy_d0": m0["accuracy"], "log_loss_d0": m0["log_loss"],
            "state_counts": json.dumps([int(v) for v in np.bincount(train_states[:, 0])]),
        })
        cmi_by_fold.append({
            f"{parent}->{child}": float(conditional_mi(
                train_states[:, FEATURE_NAMES.index(parent)],
                train_states[:, FEATURE_NAMES.index(child)],
                y[train],
            ))
            for parent, child in DAG_EDGES
        })
        print(f"fold {fold}: D6 acc={m['accuracy']:.4f} logloss={m['log_loss']:.4f} "
              f"D0 acc={m0['accuracy']:.4f} logloss={m0['log_loss']:.4f}", flush=True)

    pooled, confusion = metrics(y, pooled_pred, pooled_proba)
    d0, _ = metrics(y, pooled_pred_d0, pooled_proba_d0)
    print("fixed-config OOF:", json.dumps(pooled, indent=2), flush=True)

    v04 = np.load(V04_OOF, allow_pickle=True)
    v04_pred, v04_y = v04["pred"], v04["y"]
    if not np.array_equal(v04_y, y):
        raise RuntimeError("V0.4 OOF labels do not align")
    v05_only = int(np.sum((v04_pred != y) & (pooled_pred == y)))
    v04_only = int(np.sum((v04_pred == y) & (pooled_pred != y)))
    both_wrong = int(np.sum((v04_pred != y) & (pooled_pred != y)))
    chi2 = (abs(v05_only - v04_only) - 1.0) ** 2 / (v05_only + v04_only)

    edge_rows = []
    for parent, child in DAG_EDGES:
        key = f"{parent}->{child}"
        edge_rows.append({
            "parent": parent,
            "child": child,
            "semantic_reason": EDGE_RATIONALE[(parent, child)],
            "cmi_fold_0": cmi_by_fold[0][key],
            "cmi_fold_1": cmi_by_fold[1][key],
            "cmi_fold_2": cmi_by_fold[2][key],
            "cmi_mean": float(np.mean([fold[key] for fold in cmi_by_fold])),
        })

    np.savez_compressed(HERE / "oof_predictions.npz", pred=pooled_pred, proba=pooled_proba,
                        pred_d0=pooled_pred_d0, y=y)
    with open(HERE / "fold_metrics.csv", "w", encoding="utf-8") as handle:
        handle.write(",".join(fold_rows[0].keys()) + "\n")
        for row in fold_rows:
            handle.write(",".join(str(row[key]) for key in row) + "\n")
    with open(HERE / "oof_confusion.csv", "w", encoding="utf-8") as handle:
        handle.write("actual,predicted,count\n")
        for actual in range(10):
            for predicted in range(10):
                if confusion[actual, predicted]:
                    handle.write(f"{actual},{predicted},{confusion[actual, predicted]}\n")
    with open(HERE / "edge_semantics.csv", "w", encoding="utf-8") as handle:
        fields = list(edge_rows[0])
        handle.write(",".join(fields) + "\n")
        for row in edge_rows:
            handle.write(",".join(f'"{row[key]}"' if key == "semantic_reason" else str(row[key])
                                  for key in fields) + "\n")

    summary = {
        "status": "completed",
        "protocol": {
            "dataset": "fixed 54,000-image training subset",
            "folds": "3-fold OOF, seed 2024591037",
            "features": "12 hand-designed features, fixed before evaluation",
            "dag": "six hand-designed edges, fixed before evaluation; no structure learning",
            "discretisation": "FI-MDL max 5 states, fitted on training folds",
            "smoothing": "Laplace alpha=1, fixed a priori",
            "official_test_used": False,
        },
        "features": list(FEATURE_NAMES),
        "dag": [list(edge) for edge in DAG_EDGES],
        "oof": pooled,
        "oof_d0": d0,
        "folds": fold_rows,
        "v05_minus_v04_accuracy": float(pooled["accuracy"] - np.mean(v04_pred == v04_y)),
        "mcnemar_vs_v04": {"v05_only_correct": v05_only, "v04_only_correct": v04_only,
                           "both_wrong": both_wrong, "chi2": float(chi2)},
        "edge_semantics": edge_rows,
    }
    with open(HERE / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary["mcnemar_vs_v04"], indent=2))
    print("edges:")
    for row in edge_rows:
        print(f"  {row['parent']} -> {row['child']}  CMI={row['cmi_mean']:.4f}")


if __name__ == "__main__":
    main()
