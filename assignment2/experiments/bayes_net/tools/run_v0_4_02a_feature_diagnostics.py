"""V0.4-02a: feature-level diagnostics on the frozen 54k OOF protocol.

Computes fold-wise FI-MDL states, mutual information with the label, and a
single-feature NB accuracy for all 35 candidate features.  Only training-fold
data are used to fit discretisation and to estimate MI.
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
SOURCE = core.V04 / "01_error_analysis" / "feature_matrix_v0_4.npz"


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
    folds = core.folds(y)

    oof_states = {mode: np.zeros((len(y), values.shape[1]), dtype=np.int64) for mode in ("mdl", "q4", "q5")}
    fold_cuts: dict[str, list[dict]] = {"mdl": [], "q4": [], "q5": []}
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        for mode in ("mdl", "q4", "q5"):
            if mode == "mdl":
                tr_states, cuts, logs = core.fit_mdl(values[train], y[train], categorical={6}, max_states=4)
                va_states = core.apply_mdl(values[valid], cuts, categorical={6})
                for row in logs:
                    fold_cuts[mode].append({"fold": fold, "feature": names[row["feature_index"]],
                                            "state_count": row["state_count"], "cutpoints": row["cutpoints"],
                                            "state_counts": row["state_counts"]})
            else:
                q = 4 if mode == "q4" else 5
                tr_states, cuts = core.fit_quantile(values[train], q=q, categorical={6})
                va_states = core.apply_quantile(values[valid], cuts, categorical={6})
                for j, cut in enumerate(cuts):
                    fold_cuts[mode].append({"fold": fold, "feature": names[j],
                                            "state_count": int(va_states[:, j].max() + 1),
                                            "cutpoints": json.dumps(cut.tolist()),
                                            "state_counts": ""})
            oof_states[mode][valid] = va_states

    rows = []
    for j, name in enumerate(names):
        mi_by_fold = []
        acc_by_fold = []
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), valid)
            mi_by_fold.append(core.mutual_information(oof_states["mdl"][train, j], y[train]))
            # Single-feature NB: state counts plus Laplace, argmax over classes.
            k = int(oof_states["mdl"][:, j].max() + 1)
            counts = np.ones((10, k))
            for c in range(10):
                counts[c] += np.bincount(oof_states["mdl"][train][y[train] == c, j], minlength=k)
            probs = counts / counts.sum(1, keepdims=True)
            posterior = np.log(np.bincount(y[train], minlength=10) + 1.0) + np.log(probs[:, oof_states["mdl"][valid, j]]).T
            acc_by_fold.append(float(np.mean(np.argmax(posterior, 1) == y[valid])))
        rows.append({
            "feature": name,
            "mi_mean": float(np.mean(mi_by_fold)),
            "mi_std": float(np.std(mi_by_fold)),
            "single_nb_accuracy_mean": float(np.mean(acc_by_fold)),
            "single_nb_accuracy_std": float(np.std(acc_by_fold)),
        })
    rows.sort(key=lambda row: row["mi_mean"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["mi_rank"] = rank
    csvw(OUT / "feature_diagnostics.csv", rows)
    for mode in fold_cuts:
        csvw(OUT / f"cuts_{mode}.csv", fold_cuts[mode])

    # All-35 NB accuracy gives an optimistic representation ceiling; not a valid
    # 12-feature model, only a diagnostic.
    for mode in ("mdl", "q4", "q5"):
        pred = np.zeros(len(y), dtype=int)
        proba = np.zeros((len(y), 10))
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), valid)
            n_states = [int(max(oof_states[mode][:, j].max(), 1) + 1) for j in range(values.shape[1])]
            p, pp, _ = core.fit_predict_bn(oof_states[mode][train], y[train], oof_states[mode][valid], {}, n_states)
            pred[valid], proba[valid] = p, pp
        metrics, _ = core.metrics(y, pred, proba)
        rows.append({"feature": f"__all35_{mode}", "mi_mean": "", "mi_std": "", "single_nb_accuracy_mean": metrics["accuracy"],
                     "single_nb_accuracy_std": "", "mi_rank": ""})
        print(mode, metrics, flush=True)

    summary = {
        "status": "completed",
        "source": str(SOURCE),
        "protocol": "fold-wise FI-MDL/Q4/Q5 on the 54k frozen split; MI on training folds only",
        "top_features": rows[:15],
        "official_test_used": False,
    }
    (OUT / "feature_diagnostics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
