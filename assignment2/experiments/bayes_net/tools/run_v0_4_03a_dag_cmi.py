"""V0.4-03a: conditional mutual information among the leading 12 nodes.

CMI is computed on training folds only, after fold-local FI-MDL discretisation.
It is used to propose edge directions, not as proof that an edge improves
classification.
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
    per_fold_states = []
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        states, _, _ = core.fit_mdl(values[train][:, columns], y[train],
                                    categorical={FEATURES.index("H")}, max_states=4)
        per_fold_states.append((states, train))
        print("prepared fold", fold, flush=True)
    rows = []
    for a in range(len(FEATURES)):
        for b in range(a + 1, len(FEATURES)):
            values_by_fold = [core.conditional_mi(states[:, a], states[:, b], y[train])
                              for states, train in per_fold_states]
            rows.append({
                "feature_a": FEATURES[a], "feature_b": FEATURES[b],
                "cmi_mean_bits": float(np.mean(values_by_fold)),
                "cmi_std_bits": float(np.std(values_by_fold)),
                "cmi_fold_0": float(values_by_fold[0]),
                "cmi_fold_1": float(values_by_fold[1]),
                "cmi_fold_2": float(values_by_fold[2]),
            })
    rows.sort(key=lambda row: row["cmi_mean_bits"], reverse=True)
    csvw(OUT / "conditional_mi_pairs.csv", rows)
    summary = {
        "status": "completed",
        "features": FEATURES,
        "protocol": "fold-local FI-MDL; CMI on training folds only",
        "top_pairs": rows[:15],
        "official_test_used": False,
    }
    (OUT / "conditional_mi_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
