"""V0.5 stage 01: extract candidate features and diagnose them.

Research question
-----------------
Do hole geometry, stroke endpoints and openness features add information that
the V0.4 12-node model lacks, especially for the remaining 3/5 and 4/7/8/9
confusions?

Leakage control
---------------
Feature extraction reads images only.  Mutual information, single-feature NB
and the feature-pool upper bound are estimated with the fixed 54k three-fold
OOF protocol: MDL cut points and CPTs are fitted on the training folds only.
The official 10k test set is not read.

Outputs
-------
``feature_matrix_v0_5_ext.npz``  43 V0.4 candidates + 18 V0.5 candidates
``feature_diagnostics.csv``      MI, single-feature NB, redundancy, pair AUC
``feature_pool_upper_bound.csv`` 43-feature vs 61-feature NB OOF
``summary.json``                 key findings and protocol metadata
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

from v0_4_core import (  # noqa: E402
    fit_mdl,
    apply_mdl,
    fit_predict_bn,
    folds,
    load_base,
    metrics,
    mutual_information,
)
from bayes_net_features_v0_5 import (  # noqa: E402
    NEW_FEATURE_NAMES,
    extract_v05_new_continuous,
)

V04_MATRIX = ROOT / "experiments" / "bayes_net" / "v0_4" / "02_feature_study" / "feature_matrix_v0_4_ext.npz"
OUT = HERE
SEED = 2024591037


def load_candidates() -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    z = np.load(V04_MATRIX, allow_pickle=True)
    base = z["values"].astype(np.float64)
    labels = z["labels"].astype(np.int64)
    base_names = [str(name) for name in z["feature_names"]]
    _, _, images, image_labels, _ = load_base()
    if not np.array_equal(labels, image_labels):
        raise RuntimeError("cached feature labels do not align with the image subset")
    cache = OUT / "feature_matrix_v0_5_ext.npz"
    if cache.exists():
        cached = np.load(cache, allow_pickle=True)
        new = cached["new_values"].astype(np.float64)
        if new.shape != (len(labels), len(NEW_FEATURE_NAMES)):
            raise RuntimeError("cached V0.5 features have the wrong shape")
    else:
        print(f"extracting {len(NEW_FEATURE_NAMES)} new features for {len(images)} images ...")
        new = extract_v05_new_continuous(images)
        np.savez_compressed(
            cache,
            new_values=new,
            new_feature_names=np.asarray(NEW_FEATURE_NAMES),
            labels=labels,
            base_feature_names=np.asarray(base_names),
        )
    values = np.concatenate([base, new], axis=1)
    names = base_names + list(NEW_FEATURE_NAMES)
    return values, labels, names, new


def fold_pooled_states(values: np.ndarray, y: np.ndarray, parts: list[np.ndarray],
                       categorical: set[int], max_states: int) -> list[np.ndarray]:
    """Return OOF state matrices: each fold's validation block is encoded by
    cut points fitted on that fold's training block."""
    states = np.zeros_like(values, dtype=np.int64)
    for held in range(len(parts)):
        train = np.concatenate([parts[i] for i in range(len(parts)) if i != held])
        valid = parts[held]
        train_states, cuts, _ = fit_mdl(values[train], y[train], categorical, max_states)
        states[valid] = apply_mdl(values[valid], cuts, categorical)
    return states


def fold_mutual_information(values: np.ndarray, y: np.ndarray, parts: list[np.ndarray],
                            categorical: set[int], max_states: int = 5) -> np.ndarray:
    """Per-fold MI on the fold's own validation states, then weighted average.

    State ids must not be pooled across folds: every fold fits its own cut
    points, so state 2 in one fold need not cover the same interval as state 2
    in another fold.  Averaging within-fold MI avoids that artefact.
    """
    total = np.zeros(values.shape[1], dtype=np.float64)
    for held in range(len(parts)):
        train = np.concatenate([parts[i] for i in range(len(parts)) if i != held])
        valid = parts[held]
        _, cuts, _ = fit_mdl(values[train], y[train], categorical, max_states)
        valid_states = apply_mdl(values[valid], cuts, categorical)
        for j in range(values.shape[1]):
            total[j] += mutual_information(valid_states[:, j], y[valid]) * len(valid)
    return total / len(y)



def single_feature_nb(values: np.ndarray, y: np.ndarray, parts: list[np.ndarray],
                      categorical: set[int]) -> np.ndarray:
    accuracy = np.zeros(values.shape[1], dtype=np.float64)
    log_loss = np.zeros(values.shape[1], dtype=np.float64)
    for held in range(len(parts)):
        train = np.concatenate([parts[i] for i in range(len(parts)) if i != held])
        valid = parts[held]
        train_states, cuts, _ = fit_mdl(values[train], y[train], categorical, 5)
        valid_states = apply_mdl(values[valid], cuts, categorical)
        n_states = [int(max(train_states[:, j].max(), valid_states[:, j].max()) + 1)
                    for j in range(values.shape[1])]
        for j in range(values.shape[1]):
            pred, proba, _ = fit_predict_bn(
                train_states[:, [j]], y[train], valid_states[:, [j]], {j: []}, [n_states[j]]
            )
            m, _ = metrics(y[valid], pred, proba)
            accuracy[j] += m["accuracy"] * len(valid)
            log_loss[j] += m["log_loss"] * len(valid)
    return accuracy / len(y), log_loss / len(y)


def pool_upper_bound(values: np.ndarray, y: np.ndarray, parts: list[np.ndarray],
                     categorical: set[int], max_states: int = 5) -> dict:
    pooled_pred = np.zeros(len(y), dtype=np.int64)
    pooled_proba = np.zeros((len(y), 10), dtype=np.float64)
    for held in range(len(parts)):
        train = np.concatenate([parts[i] for i in range(len(parts)) if i != held])
        valid = parts[held]
        train_states, cuts, _ = fit_mdl(values[train], y[train], categorical, max_states)
        valid_states = apply_mdl(values[valid], cuts, categorical)
        n_states = [int(max(train_states[:, j].max(), valid_states[:, j].max()) + 1)
                    for j in range(values.shape[1])]
        parents = {j: [] for j in range(values.shape[1])}
        pred, proba, _ = fit_predict_bn(train_states, y[train], valid_states, parents, n_states)
        pooled_pred[valid] = pred
        pooled_proba[valid] = proba
    m, _ = metrics(y, pooled_pred, pooled_proba)
    return m


def pair_auc(x: np.ndarray, y: np.ndarray, left: int, right: int) -> float:
    a = x[y == left]
    b = x[y == right]
    if len(a) == 0 or len(b) == 0:
        return 0.5
    order = np.argsort(np.concatenate([a, b]), kind="mergesort")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    # Average ranks for ties.
    values = np.concatenate([a, b])
    order2 = np.argsort(values, kind="mergesort")
    sorted_values = values[order2]
    start = 0
    while start < len(sorted_values):
        stop = start + 1
        while stop < len(sorted_values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        if stop - start > 1:
            ranks[order2[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    rank_a = ranks[:len(a)].sum()
    return float((rank_a - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def main() -> None:
    values, y, names, new = load_candidates()
    parts = folds(y)
    base_count = values.shape[1] - len(NEW_FEATURE_NAMES)
    categorical = {names.index("hole_count")}
    print(f"candidate pool: {values.shape[1]} features ({len(NEW_FEATURE_NAMES)} new)")

    mi = fold_mutual_information(values, y, parts, categorical, 5)
    acc, log_loss = single_feature_nb(values, y, parts, categorical)

    v04_names = [
        "upper_horizontal_gradient_share", "lower_horizontal_gradient_share",
        "vertical_runs_middle", "horizontal_runs_top", "horizontal_runs_bottom",
        "hole_count", "largest_hole_bbox_ratio", "upper_left_bulge",
        "upper_right_bulge", "lower_left_bulge", "lower_right_bulge", "waist_ratio",
    ]
    v04_idx = [names.index(name) for name in v04_names]
    corr = np.corrcoef(values, rowvar=False)
    redundancy = np.zeros(values.shape[1], dtype=np.float64)
    redundant_with = [""] * values.shape[1]
    for j in range(values.shape[1]):
        best = 0.0
        best_name = ""
        for k in v04_idx:
            if k == j:
                continue
            value = abs(float(corr[j, k]))
            if value > best:
                best, best_name = value, names[k]
        redundancy[j] = best
        redundant_with[j] = best_name

    pairs = [(3, 5), (4, 9), (7, 9), (8, 9), (2, 8), (2, 3)]
    aucs = {f"{a}v{b}": np.asarray([pair_auc(values[:, j], y, a, b) for j in range(values.shape[1])])
            for a, b in pairs}

    v04_upper = pool_upper_bound(values[:, v04_idx], y, parts, {v04_names.index("hole_count")})
    v04_43_upper = pool_upper_bound(values[:, :base_count], y, parts, categorical)
    all_upper = pool_upper_bound(values, y, parts, categorical)
    new_idx = list(range(base_count, values.shape[1]))
    new_upper = pool_upper_bound(values[:, new_idx], y, parts, set())

    rows = []
    for j, name in enumerate(names):
        rows.append({
            "feature": name,
            "family": "v0.5_new" if j >= base_count else "v0.4_pool",
            "mi": mi[j],
            "single_nb_accuracy": acc[j],
            "single_nb_log_loss": log_loss[j],
            "max_abs_corr_with_v04_12": redundancy[j],
            "most_redundant_v04_node": redundant_with[j],
            **{f"auc_{key}": aucs[key][j] for key in aucs},
        })
    order = np.argsort(-mi)
    with open(OUT / "feature_diagnostics.csv", "w", encoding="utf-8") as handle:
        handle.write(",".join(rows[0].keys()) + "\n")
        for j in order:
            handle.write(",".join(str(rows[j][key]) for key in rows[j]) + "\n")

    with open(OUT / "feature_pool_upper_bound.csv", "w", encoding="utf-8") as handle:
        handle.write("pool,n_features,accuracy,macro_f1,log_loss\n")
        for label, m, count in (("v04_12_nodes", v04_upper, len(v04_idx)),
                                ("v04_43_pool", v04_43_upper, base_count),
                                ("v05_new_only", new_upper, len(new_idx)),
                                ("v05_all_pool", all_upper, values.shape[1])):
            handle.write(f"{label},{count},{m['accuracy']},{m['macro_f1']},{m['log_loss']}\n")

    top_new = sorted(new_idx, key=lambda j: -mi[j])[:10]
    summary = {
        "status": "completed",
        "protocol": {
            "dataset": "fixed 54,000-image training subset",
            "folds": "3-fold stratified OOF, seed 2024591037",
            "discretisation": "FI-MDL max 5 states fitted on training folds",
            "single_feature_nb": "one node + Y, fold-local MDL and CPT",
            "mi": "computed on each fold's validation states, weighted average",
            "official_test_used": False,
        },
        "pool": {"v04_43_pool": base_count, "new": len(new_idx), "total": values.shape[1]},
        "upper_bound": {
            "v04_12_nodes": v04_upper,
            "v04_43_pool": v04_43_upper,
            "v05_new_only": new_upper,
            "v05_all_pool": all_upper,
        },
        "top_new_by_mi": [
            {"feature": names[j], "mi": float(mi[j]), "single_nb_accuracy": float(acc[j]),
             "max_abs_corr_with_v04_12": float(redundancy[j]),
             **{f"auc_{key}": float(aucs[key][j]) for key in aucs}}
            for j in top_new
        ],
        "top_v04_by_mi": [
            {"feature": names[j], "mi": float(mi[j])}
            for j in sorted(range(base_count), key=lambda j: -mi[j])[:12]
        ],
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary["upper_bound"], indent=2))
    print("\nTop new features by MI:")
    for j in top_new:
        print(f"  {names[j]:28s} MI={mi[j]:.4f} NB={acc[j]:.4f} "
              f"r={redundancy[j]:.2f} AUC(4v9)={aucs['4v9'][j]:.3f} AUC(3v5)={aucs['3v5'][j]:.3f}")


if __name__ == "__main__":
    main()
