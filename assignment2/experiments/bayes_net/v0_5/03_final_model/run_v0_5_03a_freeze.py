"""V0.5 stage 03a: freeze the hand-designed final configuration.

The 12 features, six edges and Laplace smoothing are fixed by design; this
script does not select them.  It reads the fixed-configuration OOF summary
from stage 02 and writes ``config.json`` with status
``frozen_before_official_test``.  The official test set is not read.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bayes_net_v0_5 import DAG_EDGES, FEATURE_NAMES  # noqa: E402

OOF_SUMMARY = ROOT / "experiments" / "bayes_net" / "v0_5" / "02_dag_semantics" / "summary.json"


def main() -> None:
    oof = json.loads(OOF_SUMMARY.read_text(encoding="utf-8"))
    config = {
        "status": "frozen_before_official_test",
        "version": "V0.5",
        "model": "12-node hand-designed discrete Bayesian network with Laplace-smoothed CPTs",
        "design": {
            "features": "hand-designed from the V0.4 error analysis; fixed before evaluation",
            "dag": "six hand-designed edges from feature logic and semantics; no structure learning",
            "discretisation": "FI-MDL max 5 states, fitted on training data only",
            "smoothing": "Laplace alpha=1, fixed a priori",
        },
        "features": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
        "binary_threshold": 64,
        "discretization": {
            "method": "Fayyad-Irani MDL variant",
            "max_states": 5,
            "min_states": 2,
            "candidate_rule": "midpoints of adjacent distinct values",
            "root_split": "forced to the maximum-gain split if MDL rejects the root",
            "boundary_rule": "x < t goes left, x >= t goes right",
            "fitting_data": "only the current training set",
        },
        "smoothing": {
            "alpha": 1.0,
            "backoff": 0.0,
            "note": "laplace smoothing fixed a priori; hierarchical backoff is a sensitivity analysis only and is not used by the frozen model",
        },
        "dag": {
            "edges": [list(edge) for edge in DAG_EDGES],
            "source": "hand-designed from feature logic and semantics; fixed before evaluation",
            "max_feature_parents_per_node": 1,
            "y_is_root": True,
        },
        "oof_reference": {
            "accuracy": oof["oof"]["accuracy"],
            "macro_f1": oof["oof"]["macro_f1"],
            "log_loss": oof["oof"]["log_loss"],
            "d0_accuracy": oof["oof_d0"]["accuracy"],
            "d0_log_loss": oof["oof_d0"]["log_loss"],
            "source": "experiments/bayes_net/v0_5/02_dag_semantics/summary.json",
        },
        "expected_test_protocol": "fit once on the full 60,000 official training images and evaluate once on the 10,000 test images",
    }
    with open(HERE / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
