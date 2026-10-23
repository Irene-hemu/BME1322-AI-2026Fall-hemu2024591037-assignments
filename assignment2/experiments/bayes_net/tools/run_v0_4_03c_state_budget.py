"""V0.4-03c: discretisation state budget and smoothing trade-off.

Compares MDL state caps 3/4/5 and alpha 0.5/1.0/2.0 for the leading DAGs.
The purpose is to choose a model that reaches the accuracy target without
gratuitously increasing CPT sparsity.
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
    "D6_waist": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("UL", "WR"), ("Tl", "LL"), ("V", "H")],
    "D8_plus_waist": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("Tl", "LL"), ("Tu", "UL"), ("UR", "WR"),
                      ("V", "H"), ("Tl", "LR")],
    "D8_bottom": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("Hb", "LL"), ("UL", "WR"), ("Tu", "UR"),
                  ("Tl", "LR"), ("V", "H")],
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

    state_budgets = (3, 4, 5)
    per_fold: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {k: {} for k in state_budgets}
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        for budget in state_budgets:
            tr, cuts, _ = core.fit_mdl(values[train][:, columns], y[train],
                                        categorical={F["H"]}, max_states=budget)
            va = core.apply_mdl(values[valid][:, columns], cuts, categorical={F["H"]})
            per_fold[budget][fold] = (tr, va)
        print("prepared fold", fold, flush=True)

    rows, sparsity_rows = [], []
    for dag, edges in DAGS.items():
        parents = core.edge_dict([(F[p], F[c]) for p, c in edges])
        for budget in state_budgets:
            for alpha in (0.5, 1.0, 2.0):
                pred = np.zeros(len(y), dtype=int)
                proba = np.zeros((len(y), 10))
                support_all = []
                for fold, valid in enumerate(folds):
                    train = np.setdiff1d(np.arange(len(y)), valid)
                    tr, va = per_fold[budget][fold]
                    n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
                    p, pp, support = core.fit_predict_bn(tr, y[train], va, parents, n_states, alpha=alpha)
                    pred[valid], proba[valid] = p, pp
                    support_all.extend(support)
                result, _ = core.metrics(y, pred, proba)
                avg_states = float(np.mean([max(per_fold[budget][0][0][:, j].max(),
                                                per_fold[budget][0][1][:, j].max()) + 1
                                            for j in range(len(FEATURES))]))
                rows.append({"dag": dag, "extra_edges": len(edges), "state_budget": budget,
                             "alpha": alpha, "avg_observed_states": avg_states, **result})
                sparsity_rows.append({
                    "dag": dag, "state_budget": budget, "alpha": alpha,
                    "records": len(support_all),
                    "conditions": len({(row["feature_index"], row["parent_index"], row["parent_state"])
                                       for row in support_all}),
                    "zero_support_classes": int(sum(row["zero_support_classes"] for row in support_all)),
                    "low_support_classes_lt5": int(sum(row["low_support_classes_lt5"] for row in support_all)),
                    "zero_child_cells": int(sum(row["zero_child_cells"] for row in support_all)),
                })
    csvw(OUT / "state_budget_alpha_metrics.csv", rows)
    csvw(OUT / "state_budget_alpha_sparsity.csv", sparsity_rows)
    rows.sort(key=lambda row: row["accuracy"], reverse=True)
    summary = {
        "status": "completed",
        "protocol": "frozen 3-fold OOF; A_WR features; fold-local FI-MDL; CPT on training folds",
        "top": rows[:12],
        "official_test_used": False,
    }
    (OUT / "state_budget_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
