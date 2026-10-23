"""V0.4-02e: representation ceiling with all 43 candidate features.

This is not a valid submission model (the assignment allows at most 12 feature
nodes).  It estimates how much information the candidate pool contains when
node budget is ignored, which helps separate representation limits from
selection limits.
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
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    z = np.load(SOURCE, allow_pickle=True)
    values = z["values"].astype(np.float64)
    y = z["labels"].astype(np.int64)
    folds = core.folds(y)
    rows = []
    for mode in ("mdl5", "q5"):
        pred = np.zeros(len(y), dtype=int)
        proba = np.zeros((len(y), 10))
        for fold, valid in enumerate(folds):
            train = np.setdiff1d(np.arange(len(y)), valid)
            if mode == "mdl5":
                tr, cuts, _ = core.fit_mdl(values[train], y[train], categorical={6}, max_states=5)
                va = core.apply_mdl(values[valid], cuts, categorical={6})
            else:
                tr, cuts = core.fit_quantile(values[train], q=5, categorical={6})
                va = core.apply_quantile(values[valid], cuts, categorical={6})
            n_states = [int(max(tr[:, j].max(), va[:, j].max()) + 1) for j in range(tr.shape[1])]
            p, pp, _ = core.fit_predict_bn(tr, y[train], va, {}, n_states, alpha=1.0)
            pred[valid], proba[valid] = p, pp
        result, _ = core.metrics(y, pred, proba)
        rows.append({"mode": mode, "features": values.shape[1], **result})
        print(mode, result, flush=True)
    csvw(OUT / "all_feature_upper_bound.csv", rows)
    summary = {
        "status": "completed",
        "purpose": "representation ceiling, not a valid 12-node submission model",
        "features": [str(v) for v in z["feature_names"]],
        "protocol": "frozen 54k three-fold OOF",
        "results": rows,
        "official_test_used": False,
    }
    (OUT / "all_feature_upper_bound.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
