"""V0.4-02b: compare 12-feature candidate sets and MI-based selection.

All comparisons use the frozen 3-fold OOF split.  Discretisation and CPTs are
fitted on the training folds only.  The MI-selection estimate is additionally
nested: for each outer fold, the top-12 features are chosen from the two
training folds only, then evaluated on the untouched outer fold.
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
if not SOURCE.exists():
    SOURCE = core.V04 / "01_error_analysis" / "feature_matrix_v0_4.npz"
SEED = core.SEED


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


def build_sets(names: list[str]) -> dict[str, list[int]]:
    index = {name: j for j, name in enumerate(names)}
    H04 = ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "Rh", "Rv", "U", "L"]
    names_map = {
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
        "CX": "centroid_x_top", "CY": "centroid_y_left",
    }
    sets = {"H04": [index[names_map[t]] for t in H04]}
    sets["V04_C_split_bulges"] = [index[names_map[t]] for t in
                                  ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR"]]
    sets["V04_D_span_contour"] = [index[names_map[t]] for t in
                                  ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "BS", "TBR", "WR", "UL"]]
    sets["V04_E_trajectory"] = [index[names_map[t]] for t in
                                ["G", "V", "H", "A", "BS", "TBR", "MS", "WR", "UL", "UR", "LL", "LR"]]
    sets["V04_F_contour_span"] = [index[names_map[t]] for t in
                                  ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "LL", "TBR", "BS"]]
    sets["V04_H_replace_RhRv"] = [index[names_map[t]] for t in
                                  ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "U", "L", "BS", "UL"]]
    sets["V04_I_replace_RhRvUL"] = [index[names_map[t]] for t in
                                    ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "BS", "TBR", "UR", "LL"]]
    # Curvature and slope replacements for the split-bulge set.
    sets["V04_C_curvature"] = [index[names_map[t]] for t in
                               ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "ULC", "URC", "LLC", "LRC"]]
    sets["V04_C_mix_curv"] = [index[names_map[t]] for t in
                              ["G", "Tu", "Tl", "V", "H", "A", "UL", "UR", "LL", "LR", "ULC", "URC"]]
    sets["V04_C_slopes"] = [index[names_map[t]] for t in
                            ["G", "Tu", "Tl", "V", "H", "A", "UL", "UR", "LL", "LR", "ULS", "URS"]]
    sets["V04_C_span"] = [index[names_map[t]] for t in
                          ["G", "Tu", "Tl", "V", "H", "A", "UL", "UR", "LL", "LR", "BS", "TBR"]]
    sets["V04_C_drop_Hb"] = [index[names_map[t]] for t in
                             ["G", "Tu", "Tl", "V", "Ht", "H", "A", "UL", "UR", "LL", "LR", "BS"]]
    sets["V04_C_drop_Ht"] = [index[names_map[t]] for t in
                             ["G", "Tu", "Tl", "V", "Hb", "H", "A", "UL", "UR", "LL", "LR", "TBR"]]
    sets["V04_C_no_Tl"] = [index[names_map[t]] for t in
                           ["G", "Tu", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS"]]
    sets["V04_C_no_G"] = [index[names_map[t]] for t in
                          ["Tu", "Tl", "V", "Ht", "Hb", "H", "A", "UL", "UR", "LL", "LR", "BS"]]
    sets["V04_E_curvature"] = [index[names_map[t]] for t in
                               ["G", "V", "H", "A", "UL", "UR", "LL", "LR", "ULC", "URC", "BS", "TBR"]]
    sets["V04_C_curv_span"] = [index[names_map[t]] for t in
                               ["G", "Tu", "V", "H", "A", "UL", "UR", "LL", "LR", "ULC", "BS", "TBR"]]
    return sets


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SOURCE, allow_pickle=True)
    values = z["values"].astype(np.float64)
    y = z["labels"].astype(np.int64)
    names = [str(v) for v in z["feature_names"]]
    folds = core.folds(y)
    # Correct the placeholder G set: use actual new-feature names.
    index = {name: j for j, name in enumerate(names)}
    sets = build_sets(names)
    sets["V04_G_new_only"] = [index[n] for n in
                              ["bottom_span_ratio", "top_bottom_span_ratio", "waist_ratio",
                               "upper_left_bulge", "lower_left_bulge", "mid_span_ratio",
                               "lower_right_bulge", "upper_right_gap", "upper_left_gap",
                               "lower_left_gap", "top_span_ratio", "centroid_x_top"]]

    modes = {"mdl": 4, "q4": 4, "q5": 5}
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
        print("prepared fold", fold, flush=True)

    rows = []
    fold_rows = []
    predictions: dict[tuple[str, str], np.ndarray] = {}
    for set_name, columns in sets.items():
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
            rows.append({"set": set_name, "mode": mode, "features": "|".join(names[j] for j in columns), **result})
            predictions[(set_name, mode)] = pred
    csvw(OUT / "feature_set_metrics.csv", rows)
    csvw(OUT / "feature_set_fold_metrics.csv", fold_rows)

    # MI-based selection, nested (selection labels are the two training folds only).
    nested_rows = []
    nested_pred = {mode: np.zeros(len(y), dtype=int) for mode in modes}
    nested_proba = {mode: np.zeros((len(y), 10)) for mode in modes}
    for outer, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        for mode in modes:
            tr_all, va_all = per_fold[mode][outer]
            mi = [core.mutual_information(tr_all[:, j], y[train]) for j in range(values.shape[1])]
            top = np.argsort(mi)[::-1][:12]
            tr, va = tr_all[:, top], va_all[:, top]
            n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
            p, pp, _ = core.fit_predict_bn(tr, y[train], va, {}, n_states, alpha=1.0)
            nested_pred[mode][valid] = p
            nested_proba[mode][valid] = pp
            nested_rows.append({"outer_fold": outer, "mode": mode, "selected": "|".join(names[j] for j in top),
                                "accuracy": float(np.mean(p == y[valid]))})
    for mode in modes:
        result, _ = core.metrics(y, nested_pred[mode], nested_proba[mode])
        rows.append({"set": "NESTED_TOP12_MI", "mode": mode, "features": "fold-specific", **result})
        print("nested", mode, result, flush=True)
    csvw(OUT / "nested_mi_selection.csv", nested_rows)
    csvw(OUT / "feature_set_metrics_with_nested.csv", rows)

    # Global top-12 MI set for the frozen candidate.
    global_mi = []
    for j, name in enumerate(names):
        oof = np.zeros(len(y), dtype=int)
        for fold, valid in enumerate(folds):
            oof[valid] = per_fold["mdl"][fold][1][:, j]
        global_mi.append(core.mutual_information(oof, y))
    order = np.argsort(global_mi)[::-1]
    top12 = order[:12].tolist()
    for mode in modes:
        pred = np.zeros(len(y), dtype=int)
        proba = np.zeros((len(y), 10))
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), valid)
            tr_all, va_all = per_fold[mode][fold]
            tr, va = tr_all[:, top12], va_all[:, top12]
            n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
            p, pp, _ = core.fit_predict_bn(tr, y[train], va, {}, n_states, alpha=1.0)
            pred[valid], proba[valid] = p, pp
        result, _ = core.metrics(y, pred, proba)
        rows.append({"set": "GLOBAL_TOP12_MI", "mode": mode,
                     "features": "|".join(names[j] for j in top12), **result})
        print("global top12", mode, result, flush=True)
    csvw(OUT / "feature_set_metrics_final.csv", rows)
    summary = {
        "status": "completed",
        "protocol": "frozen 3-fold OOF on 54k; fold-local discretisation; NB (Y only)",
        "global_top12_mi": [names[j] for j in top12],
        "global_top12_mi_values": [float(global_mi[j]) for j in top12],
        "official_test_used": False,
        "note": "GLOBAL_TOP12_MI selects features with all 54k labels; NESTED_TOP12_MI is the honest estimate of that selection rule.",
    }
    (OUT / "feature_set_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
