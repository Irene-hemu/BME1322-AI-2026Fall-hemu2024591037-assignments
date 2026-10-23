"""V0.4-03d: re-check leading feature sets under the 5-state MDL budget.

The feature ranking was first performed at 4 states.  This script checks
whether the leading set remains best when MDL is allowed 5 states, and reports
fold-level stability for the final candidates.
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
NAME_MAP = {
    "G": "global_horizontal_gradient_share", "Tu": "upper_horizontal_gradient_share",
    "Tl": "lower_horizontal_gradient_share", "V": "vertical_runs_middle",
    "Ht": "horizontal_runs_top", "Hb": "horizontal_runs_bottom", "H": "hole_count",
    "A": "largest_hole_bbox_ratio", "Rh": "longest_horizontal_run", "Rv": "longest_vertical_run",
    "U": "upper_lateral_bulge", "L": "lower_lateral_bulge",
    "UL": "upper_left_bulge", "UR": "upper_right_bulge",
    "LL": "lower_left_bulge", "LR": "lower_right_bulge",
    "TS": "top_span_ratio", "BS": "bottom_span_ratio", "MS": "mid_span_ratio",
    "WR": "waist_ratio", "TBR": "top_bottom_span_ratio",
    "ULC": "upper_left_curvature", "URC": "upper_right_curvature",
    "LLC": "lower_left_curvature", "LRC": "lower_right_curvature",
}
SETS = {
    "A_WR": ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "WR"],
    "A_best_BS": ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS"],
    "A_TBR": ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "TBR"],
    "A_no_Ht": ["Tu", "Tl", "V", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR"],
    "A_dropTu_addTBR": ["Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR"],
    "A_curv_span": ["G", "Tu", "V", "H", "A", "UL", "UR", "LL", "LR", "ULC", "BS", "TBR"],
    "V04_C_split": ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR"],
    "A_mix_LLC": ["Tu", "Tl", "V", "Ht", "H", "A", "UL", "UR", "LL", "LR", "LLC", "BS"],
}
DAGS = {
    "NB": [],
    "D6_waist": [("H", "A"), ("Ht", "Hb"), ("Tu", "Ht"), ("UL", "WR"), ("Tl", "LL"), ("V", "H")],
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
    z = np.load(SOURCE, allow_pickle=True)
    values = z["values"].astype(np.float64)
    y = z["labels"].astype(np.int64)
    names = [str(v) for v in z["feature_names"]]
    index = {name: j for j, name in enumerate(names)}
    folds = core.folds(y)

    # Precompute 5-state MDL states per feature set, per fold.
    state_cache: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for set_name, features in SETS.items():
        columns = [index[NAME_MAP[feature]] for feature in features]
        state_cache[set_name] = {}
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), valid)
            tr, cuts, _ = core.fit_mdl(values[train][:, columns], y[train],
                                        categorical={features.index("H")}, max_states=5)
            va = core.apply_mdl(values[valid][:, columns], cuts, categorical={features.index("H")})
            state_cache[set_name][fold] = (tr, va)
        print("prepared", set_name, flush=True)

    rows, fold_rows = [], []
    for set_name, features in SETS.items():
        local = {name: j for j, name in enumerate(features)}
        for dag_name, edges in DAGS.items():
            if dag_name == "D6_waist" and set_name != "A_WR":
                continue
            converted = [(local[p], local[c]) for p, c in edges]
            if not core.validate_edges(converted, len(features)):
                raise ValueError((set_name, dag_name))
            parents = core.edge_dict(converted)
            pred = np.zeros(len(y), dtype=int)
            proba = np.zeros((len(y), 10))
            for fold, valid in enumerate(folds):
                train = np.setdiff1d(np.arange(len(y)), valid)
                tr, va = state_cache[set_name][fold]
                n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
                p, pp, _ = core.fit_predict_bn(tr, y[train], va, parents, n_states, alpha=1.0)
                pred[valid], proba[valid] = p, pp
                result, _ = core.metrics(y[valid], p, pp)
                fold_rows.append({"set": set_name, "dag": dag_name, "fold": fold, **result})
            result, _ = core.metrics(y, pred, proba)
            rows.append({"set": set_name, "dag": dag_name, "features": "|".join(features), **result})
    csvw(OUT / "budget5_feature_recheck.csv", rows)
    csvw(OUT / "budget5_feature_recheck_fold.csv", fold_rows)
    rows.sort(key=lambda row: row["accuracy"], reverse=True)
    summary = {
        "status": "completed",
        "protocol": "frozen 3-fold OOF; MDL max_states=5; alpha=1.0",
        "best": rows[:8],
        "official_test_used": False,
    }
    (OUT / "budget5_recheck_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
