"""V0.4-03b: manual DAG comparison on the leading 12-node set (A_WR).

Every DAG keeps Y as the root and gives each feature at most one feature
parent.  Nominal state counts are 2-4 from FI-MDL; CPTs use Laplace alpha=1.0.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import v0_4_core as core  # noqa: E402

OUT = core.V04 / "03_dag_discretization"
SOURCE = core.V04 / "02_feature_study" / "feature_matrix_v0_4_ext.npz"
FEATURES = ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "WR"]
NAME_MAP = {
    "Tu": "upper_horizontal_gradient_share", "Tl": "lower_horizontal_gradient_share",
    "V": "vertical_runs_middle", "Ht": "horizontal_runs_top", "Hb": "horizontal_runs_bottom",
    "H": "hole_count", "A": "largest_hole_bbox_ratio", "UL": "upper_left_bulge",
    "UR": "upper_right_bulge", "LL": "lower_left_bulge", "LR": "lower_right_bulge",
    "WR": "waist_ratio",
}
F = {name: j for j, name in enumerate(FEATURES)}

DAGS = {
    "D0_NB": [],
    "D2_H_A___Ht_Hb": [("H", "A"), ("Ht", "Hb")],
    "D2_H_A___Hb_Ht": [("H", "A"), ("Hb", "Ht")],
    "D2_H_A___UR_WR": [("H", "A"), ("UR", "WR")],
    "D4_bulges": [("H", "A"), ("Ht", "Hb"), ("Tu", "UL"), ("Tl", "LL")],
    "D4_bulges_R": [("H", "A"), ("Ht", "Hb"), ("Tu", "UR"), ("Tl", "LR")],
    "D4_chain": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("V", "H")],
    "D4_mixed": [("H", "A"), ("Ht", "Hb"), ("UR", "WR"), ("V", "H")],
    "D4_rev": [("H", "A"), ("Hb", "Ht"), ("Tu", "UL"), ("Tl", "LL")],
    "D6_bulges": [("H", "A"), ("Ht", "Hb"), ("Tu", "UL"), ("Tu", "UR"), ("Tl", "LL"), ("Tl", "LR")],
    "D6_chain": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("UR", "WR"), ("V", "H"), ("Tl", "LL")],
    "D6_mixed": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("Tu", "UL"), ("UR", "WR"), ("V", "H")],
    "D6_waist": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("UL", "WR"), ("Tl", "LL"), ("V", "H")],
    "D6_hole_waist": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("H", "WR"), ("V", "H"), ("Tl", "LL")],
    "D8_full": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("Tu", "UL"), ("Tu", "UR"), ("Tl", "LL"),
                ("Tl", "LR"), ("UR", "WR")],
    "D8_plus_waist": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("Tl", "LL"), ("Tu", "UL"), ("UR", "WR"),
                      ("V", "H"), ("Tl", "LR")],
    "D8_bottom": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("Hb", "LL"), ("UL", "WR"), ("Tu", "UR"),
                  ("Tl", "LR"), ("V", "H")],
    "D8_rev": [("H", "A"), ("Hb", "Ht"), ("Tu", "Hb"), ("Tu", "UL"), ("Tu", "UR"), ("Tl", "LL"),
               ("Tl", "LR"), ("UR", "WR")],
}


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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SOURCE, allow_pickle=True)
    values = z["values"].astype(np.float64)
    y = z["labels"].astype(np.int64)
    names = [str(v) for v in z["feature_names"]]
    index = {name: j for j, name in enumerate(names)}
    columns = [index[NAME_MAP[feature]] for feature in FEATURES]
    folds = core.folds(y)

    edges_by_dag = {}
    for dag, edges in DAGS.items():
        converted = [(F[parent], F[child]) for parent, child in edges]
        if not core.validate_edges(converted, len(FEATURES)):
            raise ValueError(f"invalid DAG {dag}: {edges}")
        edges_by_dag[dag] = converted

    modes = {"mdl": 4, "q5": 5}
    per_fold: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {mode: {} for mode in modes}
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        for mode, q in modes.items():
            if mode == "mdl":
                tr, cuts, _ = core.fit_mdl(values[train][:, columns], y[train],
                                            categorical={F["H"]}, max_states=4)
                va = core.apply_mdl(values[valid][:, columns], cuts, categorical={F["H"]})
            else:
                tr, cuts = core.fit_quantile(values[train][:, columns], q=q, categorical={F["H"]})
                va = core.apply_quantile(values[valid][:, columns], cuts, categorical={F["H"]})
            per_fold[mode][fold] = (tr, va)
        print("prepared fold", fold, flush=True)

    rows, fold_rows, support_rows, confusion_rows = [], [], [], []
    predictions = {}
    for dag, edges in edges_by_dag.items():
        parents = core.edge_dict(edges)
        for mode in modes:
            pred = np.zeros(len(y), dtype=int)
            proba = np.zeros((len(y), 10))
            for fold, valid in enumerate(folds):
                train = np.setdiff1d(np.arange(len(y)), valid)
                tr, va = per_fold[mode][fold]
                n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
                p, pp, support = core.fit_predict_bn(tr, y[train], va, parents, n_states, alpha=1.0)
                pred[valid], proba[valid] = p, pp
                result, _ = core.metrics(y[valid], p, pp)
                fold_rows.append({"dag": dag, "mode": mode, "fold": fold, **result})
                for row in support:
                    support_rows.append({"dag": dag, "mode": mode, "fold": fold,
                                         "feature": FEATURES[row["feature_index"]],
                                         "parent": "Y" if row["parent_index"] < 0 else FEATURES[row["parent_index"]],
                                         **{k: v for k, v in row.items() if k not in ("feature_index", "parent_index")}})
            result, cm = core.metrics(y, pred, proba)
            rows.append({"dag": dag, "mode": mode, "extra_edges": len(edges),
                         "edges": "|".join(f"{p}->{c}" for p, c in DAGS[dag]), **result})
            predictions[(dag, mode)] = (pred, proba)
            for actual, predicted in ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2)):
                confusion_rows.append({"dag": dag, "mode": mode, "actual": actual,
                                       "predicted": predicted, "count": int(cm[actual, predicted])})
    csvw(OUT / "dag_metrics.csv", rows)
    csvw(OUT / "dag_fold_metrics.csv", fold_rows)
    csvw(OUT / "dag_selected_confusions.csv", confusion_rows)

    sparsity = []
    for dag in DAGS:
        for mode in modes:
            subset = [row for row in support_rows if row["dag"] == dag and row["mode"] == mode]
            sparsity.append({
                "dag": dag, "mode": mode, "records": len(subset),
                "zero_support_classes": int(sum(row["zero_support_classes"] for row in subset)),
                "low_support_classes_lt5": int(sum(row["low_support_classes_lt5"] for row in subset)),
                "zero_child_cells": int(sum(row["zero_child_cells"] for row in subset)),
                "conditions": len({(row["feature"], row["parent"], row["parent_state"]) for row in subset}),
            })
    csvw(OUT / "dag_cpt_sparsity.csv", sparsity)
    csvw(OUT / "dag_cpt_support.csv", support_rows)

    rows.sort(key=lambda row: row["accuracy"], reverse=True)
    best = rows[0]
    # Alpha sensitivity for the best DAG.
    alpha_rows = []
    dag = best["dag"]
    parents = core.edge_dict(edges_by_dag[dag])
    for mode in modes:
        for alpha in (0.5, 1.0, 2.0):
            pred = np.zeros(len(y), dtype=int)
            proba = np.zeros((len(y), 10))
            for fold, valid in enumerate(folds):
                train = np.setdiff1d(np.arange(len(y)), valid)
                tr, va = per_fold[mode][fold]
                n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
                p, pp, _ = core.fit_predict_bn(tr, y[train], va, parents, n_states, alpha=alpha)
                pred[valid], proba[valid] = p, pp
            result, _ = core.metrics(y, pred, proba)
            alpha_rows.append({"dag": dag, "mode": mode, "alpha": alpha, **result})
    csvw(OUT / "dag_alpha_sensitivity.csv", alpha_rows)
    np.savez_compressed(OUT / "best_dag_predictions.npz", pred=predictions[(dag, best["mode"])][0],
                        proba=predictions[(dag, best["mode"])][1], y=y)

    summary = {
        "status": "completed",
        "features": FEATURES,
        "modes": modes,
        "protocol": "frozen 3-fold OOF; fold-local discretisation; CPT on training folds",
        "best": best,
        "top5": rows[:5],
        "official_test_used": False,
        "note": "Edges are probabilistic factorisation choices, not causal claims.",
    }
    (OUT / "dag_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
