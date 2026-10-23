"""Build the extended V0.4 candidate matrix (35 bases + 8 curvature/slope terms)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import v0_4_core as core  # noqa: E402

COMMON = core.COMMON
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))
from features_v0_4 import CURVATURE_NAMES, extract_curvature_features  # noqa: E402

OUT = core.V04 / "02_feature_study"
SOURCE = core.V04 / "01_error_analysis" / "feature_matrix_v0_4.npz"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SOURCE, allow_pickle=True)
    values = z["values"].astype(np.float64)
    names = [str(v) for v in z["feature_names"]]
    labels = z["labels"].astype(np.int64)
    base, base_names, images, base_labels, _ = core.load_base()
    assert np.array_equal(labels, base_labels)
    curvature = extract_curvature_features(images)
    extended = np.c_[values, curvature]
    extended_names = names + list(CURVATURE_NAMES)
    np.savez_compressed(OUT / "feature_matrix_v0_4_ext.npz", values=extended, labels=labels,
                        feature_names=np.array(extended_names))
    summary = {
        "status": "completed",
        "shape": list(extended.shape),
        "base_features": len(names),
        "added": list(CURVATURE_NAMES),
        "finite": bool(np.isfinite(extended).all()),
        "official_test_used": False,
    }
    (OUT / "extended_matrix_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
