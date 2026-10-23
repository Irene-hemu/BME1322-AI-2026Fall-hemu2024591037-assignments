"""V0.4-04a: validate the submission-facing model against the OOF result.

This script uses only the final ``src/bayes_net_features_v0_4.py`` module on
the frozen 54k split.  It must reproduce the 5-state MDL + D6-waist OOF
metrics before the official test set is read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "assignment2-data" / "assignment2-data" / "mnist"),
                str(ROOT / "experiments" / "bayes_net" / "tools")]
from bayes_net_features_v0_4 import BayesNetV04  # noqa: E402
from mnist_loader import _read_idx  # noqa: E402
import v0_4_core as core  # noqa: E402

OUT = ROOT / "experiments" / "bayes_net" / "v0_4" / "04_final_model"
DATA = ROOT / "assignment2-data" / "assignment2-data" / "mnist"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = np.load(ROOT / "experiments" / "bayes_net" / "v0_2" / "feature_pool_diagnostics" / "feature_matrix.npz",
                   allow_pickle=True)
    y = base["labels"].astype(np.int64)
    images = _read_idx(DATA / "train-images-idx3-ubyte.gz")[base["sample_index"]]
    folds = core.folds(y)
    pred = np.zeros(len(y), dtype=int)
    proba = np.zeros((len(y), 10))
    fold_rows = []
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        model = BayesNetV04(alpha=1.0, max_states=5).fit(images[train], y[train])
        p = model.predict(images[valid])
        pp = model.predict_proba(images[valid])
        pred[valid], proba[valid] = p, pp
        result, _ = core.metrics(y[valid], p, pp)
        fold_rows.append({"fold": fold, **result})
        print("fold", fold, result, flush=True)
    result, cm = core.metrics(y, pred, proba)
    print("pooled", result, flush=True)
    np.savez_compressed(OUT / "oof_predictions_final_module.npz", pred=pred, proba=proba, y=y)
    np.savetxt(OUT / "oof_confusion_final_module.csv", cm, delimiter=",", fmt="%d")
    summary = {
        "status": "completed",
        "model": "V0.4 final module: A_WR features, T=64, MDL 2-5 states, D6-waist DAG, alpha=1.0",
        "protocol": "frozen 3-fold OOF on 54k training subset",
        "pooled": result,
        "folds": fold_rows,
        "official_test_used": False,
    }
    (OUT / "oof_validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
