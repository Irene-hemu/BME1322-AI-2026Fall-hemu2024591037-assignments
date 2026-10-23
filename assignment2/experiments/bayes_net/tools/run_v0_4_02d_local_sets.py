"""V0.4-02d: focused local feature-set search around the split-bulge set.

The search is deliberately small and theory-driven: it removes one node or
swaps one node at a time, rather than running an unconstrained search over all
subsets.  Fold-level results are reported so that a gain that appears in only
one fold is not mistaken for a stable improvement.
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

OUT = core.V04 / "02_feature_study"
SOURCE = OUT / "feature_matrix_v0_4_ext.npz"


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
        "ULS": "upper_left_slope", "URS": "upper_right_slope",
        "LLS": "lower_left_slope", "LRS": "lower_right_slope",
    }
    folds = core.folds(y)

    base = ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS"]
    catalog = {
        "A_best_BS": base,
        "A_TBR": [("TBR" if t == "BS" else t) for t in base],
        "A_WR": [("WR" if t == "BS" else t) for t in base],
        "A_LLC": [("LLC" if t == "BS" else t) for t in base],
        "A_LRC": [("LRC" if t == "BS" else t) for t in base],
        "A_ULC": [("ULC" if t == "BS" else t) for t in base],
        "A_TS": [("TS" if t == "BS" else t) for t in base],
        "A_dropHt_addTBR": [t for t in base if t != "Ht"] + ["TBR"],
        "A_dropHb_addTBR": [t for t in base if t != "Hb"] + ["TBR"],
        "A_dropTu_addTBR": [t for t in base if t != "Tu"] + ["TBR"],
        "A_dropTl_addTBR": [t for t in base if t != "Tl"] + ["TBR"],
        "A_dropV_addTBR": [t for t in base if t != "V"] + ["TBR"],
        "A_dropH_addTBR": [t for t in base if t != "H"] + ["TBR"],
        "A_curv4": ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "ULC", "URC", "LLC", "LRC", "BS"],
        "A_mix_LLC": ["Tu", "Tl", "V", "Ht", "H", "A", "UL", "UR", "LL", "LR", "LLC", "BS"],
        "A_mix_LRC": ["Tu", "Tl", "V", "Ht", "H", "A", "UL", "UR", "LL", "LR", "LRC", "BS"],
        "A_no_orient_span": ["V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR", "WR"],
        "A_no_orient_curv": ["V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR", "LLC"],
        "A_no_Ht": ["Tu", "Tl", "V", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR"],
        "A_no_Hb": ["Tu", "Tl", "V", "Ht", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR"],
        "A_no_V": ["Tu", "Tl", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR"],
        "A_swap_Tu_TBR": ["TBR", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS"],
        "A_swap_Tl_TBR": ["Tu", "TBR", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS"],
        "A_swap_Ht_TBR": ["Tu", "Tl", "V", "TBR", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS"],
        "A_swap_Hb_TBR": ["Tu", "Tl", "V", "Ht", "TBR", "H", "A", "UL", "UR", "LL", "LR", "BS"],
    }
    for name, features in catalog.items():
        if len(features) != 12 or len(set(features)) != 12:
            raise ValueError((name, features))
        columns = [index[NAME_MAP[feature]] for feature in features]
    print("catalog", len(catalog), flush=True)

    modes = {"mdl": 4, "q5": 5}
    per_fold: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {mode: {} for mode in modes}
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        for mode, q in modes.items():
            if mode == "mdl":
                tr, cuts, _ = core.fit_mdl(values[train], y[train], categorical={6}, max_states=4)
                va = core.apply_mdl(values[valid], cuts, categorical={6})
            else:
                tr, cuts = core.fit_quantile(values[train], q=q, categorical={6})
                va = core.apply_quantile(values[valid], cuts, categorical={6})
            per_fold[mode][fold] = (tr, va)

    rows, fold_rows = [], []
    best_predictions = {}
    for set_name, features in catalog.items():
        columns = [index[NAME_MAP[feature]] for feature in features]
        for mode in modes:
            pred = np.zeros(len(y), dtype=int)
            proba = np.zeros((len(y), 10))
            for fold, valid in enumerate(folds):
                train = np.setdiff1d(np.arange(len(y)), valid)
                tr_all, va_all = per_fold[mode][fold]
                tr, va = tr_all[:, columns], va_all[:, columns]
                n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
                p, pp, _ = core.fit_predict_bn(tr, y[train], va, {}, n_states, alpha=1.0)
                pred[valid], proba[valid] = p, pp
                result, _ = core.metrics(y[valid], p, pp)
                fold_rows.append({"set": set_name, "mode": mode, "fold": fold, **result})
            result, _ = core.metrics(y, pred, proba)
            rows.append({"set": set_name, "mode": mode, "features": "|".join(features), **result})
            if set_name in ("A_best_BS", "A_TBR", "A_no_Ht", "A_dropTu_addTBR"):
                best_predictions[(set_name, mode)] = (pred, proba)
    csvw(OUT / "local_set_metrics.csv", rows)
    csvw(OUT / "local_set_fold_metrics.csv", fold_rows)

    # Alpha sensitivity for the two leading sets.
    alpha_rows = []
    for set_name in ("A_best_BS", "A_no_Ht", "A_dropTu_addTBR"):
        columns = [index[NAME_MAP[feature]] for feature in catalog[set_name]]
        for mode in modes:
            for alpha in (0.5, 1.0, 2.0):
                pred = np.zeros(len(y), dtype=int)
                proba = np.zeros((len(y), 10))
                for fold, valid in enumerate(folds):
                    train = np.setdiff1d(np.arange(len(y)), valid)
                    tr_all, va_all = per_fold[mode][fold]
                    tr, va = tr_all[:, columns], va_all[:, columns]
                    n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
                    p, pp, _ = core.fit_predict_bn(tr, y[train], va, {}, n_states, alpha=alpha)
                    pred[valid], proba[valid] = p, pp
                result, _ = core.metrics(y, pred, proba)
                alpha_rows.append({"set": set_name, "mode": mode, "alpha": alpha, **result})
    csvw(OUT / "alpha_sensitivity.csv", alpha_rows)

    rows.sort(key=lambda row: row["accuracy"], reverse=True)
    summary = {
        "status": "completed",
        "protocol": "frozen 3-fold OOF; fold-local MDL/Q5; NB; alpha=1.0",
        "best": rows[:8],
        "official_test_used": False,
        "search_scope": "single-node removal/swap around A_best_BS; not an exhaustive subset search",
    }
    (OUT / "local_set_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
