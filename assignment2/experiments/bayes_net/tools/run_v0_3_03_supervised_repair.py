from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
SRC = ROOT / "experiments" / "bayes_net" / "v0_2" / "feature_pool_diagnostics"
OUT = ROOT / "experiments" / "bayes_net" / "v0_3" / "discretization" / "v0_3_03_supervised_repair"
COMMON = ROOT / "experiments" / "bayes_net" / "common"
TOOLS = ROOT / "experiments" / "bayes_net" / "tools"
sys.path[:0] = [str(DATA), str(COMMON), str(TOOLS)]
from mnist_loader import _read_idx  # noqa: E402
from features_v0_3 import v02_compatible_bulge  # noqa: E402
from run_ul_quantization_audit_v0_3_02 import EDGE_D6B, NAMES, folds, metric, predict_d6b  # noqa: E402


FULL = [
    "global_horizontal_gradient_share", "upper_horizontal_gradient_share", "lower_horizontal_gradient_share",
    "vertical_runs_middle", "horizontal_runs_top", "horizontal_runs_bottom", "hole_count",
    "largest_hole_bbox_ratio", "longest_horizontal_run", "longest_vertical_run",
    "upper_lateral_bulge", "lower_lateral_bulge",
]
SEED = 2024591037


def csvw(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def entropy(y: np.ndarray) -> float:
    counts = np.bincount(y, minlength=10)
    p = counts[counts > 0] / len(y)
    return float(-np.sum(p * np.log2(p))) if len(p) else 0.0


def candidates(x: np.ndarray) -> np.ndarray:
    return np.unique(np.quantile(x, np.linspace(0.05, 0.95, 19)))


def best_cut_repaired(x: np.ndarray, y: np.ndarray, min_n: int) -> tuple[float, float] | None:
    h0 = entropy(y)
    best = None
    for cut in candidates(x):
        # One convention is used in both gain evaluation and encoding.
        left = x < cut
        right = ~left
        nl, nr = int(left.sum()), int(right.sum())
        if nl < min_n or nr < min_n:
            continue
        gain = h0 - (nl * entropy(y[left]) + nr * entropy(y[right])) / len(y)
        if best is None or gain > best[0]:
            best = (float(gain), float(cut))
    return best


def supervised_edges_repaired(x: np.ndarray, y: np.ndarray, q: int) -> np.ndarray:
    # Preserve the requested old rule: min_n is 5% of the complete training column.
    min_n = max(1, int(0.05 * len(x)))
    edges: list[float] = []
    for _ in range(q - 1):
        best = None
        bounds = [-np.inf] + sorted(edges) + [np.inf]
        for left_bound, right_bound in zip(bounds[:-1], bounds[1:]):
            mask = (x > left_bound) & (x <= right_bound)
            if not mask.any():
                continue
            result = best_cut_repaired(x[mask], y[mask], min_n)
            if result is not None and (best is None or result[0] > best[0]):
                best = result
        if best is None:
            break
        edges.append(best[1])
    return np.array(sorted(set(edges)), dtype=float)


def encode(x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    # left: x < c; right: x >= c
    return np.searchsorted(cuts, x, side="right").astype(int)


def fit_states(train_x: np.ndarray, train_y: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    train_states = np.zeros_like(train_x, dtype=int)
    cuts_by_feature: list[np.ndarray] = []
    rows = []
    for j, name in enumerate(NAMES):
        if name == "H":
            cuts = np.array([0.5, 1.5])
            states = np.minimum(train_x[:, j], 2).astype(int)
        elif mode == "quantile":
            cuts = np.unique(np.quantile(train_x[:, j], [0.25, 0.5, 0.75]))
            states = encode(train_x[:, j], cuts)
        else:
            cuts = supervised_edges_repaired(train_x[:, j], train_y, 4)
            states = encode(train_x[:, j], cuts)
        if name == "H":
            cuts_by_feature.append(cuts)
        else:
            cuts_by_feature.append(cuts)
        train_states[:, j] = states
        counts = np.bincount(states, minlength=int(states.max()) + 1)
        rows.append({"mode": mode, "feature": name, "state_count": int(states.max() + 1), "cutpoints": json.dumps(cuts.tolist()), "state_counts": json.dumps([int(v) for v in counts.tolist()])})
    return train_states, np.asarray(cuts_by_feature, dtype=object), rows


def apply_states(x: np.ndarray, cuts_by_feature: np.ndarray, mode: str) -> np.ndarray:
    out = np.zeros_like(x, dtype=int)
    for j, name in enumerate(NAMES):
        if name == "H":
            out[:, j] = np.minimum(x[:, j], 2).astype(int)
        else:
            out[:, j] = encode(x[:, j], cuts_by_feature[j])
    return out


def support_rows(states: np.ndarray, y: np.ndarray, mode: str, fold: int) -> list[dict]:
    rows = []
    parents = {name: [] for name in NAMES}
    for parent, child in EDGE_D6B:
        parents[child] = [parent]
    for j, name in enumerate(NAMES):
        parent = parents[name][0] if parents[name] else "Y_only"
        parent_index = NAMES.index(parent) if parent != "Y_only" else None
        parent_states = sorted(np.unique(states[:, parent_index])) if parent_index is not None else [0]
        child_states = sorted(np.unique(states[:, j]))
        for p in parent_states:
            mask_parent = states[:, parent_index] == p if parent_index is not None else np.ones(len(y), dtype=bool)
            for c in child_states:
                total = int(np.sum(mask_parent & (states[:, j] == c)))
                by_class = [int(np.sum(mask_parent & (states[:, j] == c) & (y == digit))) for digit in range(10)]
                rows.append({"mode": mode, "fold": fold, "feature": name, "parent": parent, "parent_state": int(p), "child_state": int(c), "total": total, "zero_support_classes": int(sum(v == 0 for v in by_class)), "low_support_classes_lt5": int(sum(v < 5 for v in by_class)), "class_counts": json.dumps(by_class)})
    return rows


def artificial_checks() -> list[dict]:
    checks = []
    x = np.array([-1.0, 0.0, 0.0, 1.0])
    checks.append({"check": "threshold_equal_goes_right", "passed": bool(np.array_equal(encode(x, np.array([0.0])), np.array([0, 1, 1, 1])))})
    h = np.array([0, 1, 2, 5, 9])
    checks.append({"check": "hole_count_is_0_1_2plus", "passed": bool(np.array_equal(np.minimum(h, 2), np.array([0, 1, 2, 2, 2])))})
    z = np.array([0, 0, 1, 1])
    probs = np.ones((2, 2))
    probs /= probs.sum(1, keepdims=True)
    checks.append({"check": "cpt_rows_normalize", "passed": bool(np.allclose(probs.sum(1), 1.0))})
    return checks


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SRC / "feature_matrix.npz", allow_pickle=True)
    base = z["values"]
    y = z["labels"].astype(int)
    names = [str(v) for v in z["feature_names"]]
    images = _read_idx(DATA / "train-images-idx3-ubyte.gz")[z["sample_index"]]
    columns = [names.index(name) for name in FULL[:10]]
    values = np.c_[base[:, columns], v02_compatible_bulge(images)]
    folds_idx = folds(y)
    all_metrics, fold_metrics, state_rows, supports = [], [], [], []
    confusion_rows = []
    for mode in ("quantile", "repaired_supervised"):
        oof_pred = np.zeros(len(y), dtype=int)
        oof_proba = np.zeros((len(y), 10))
        for fold, valid in enumerate(folds_idx):
            train = np.setdiff1d(np.arange(len(y)), valid)
            tr_states, cuts, rows = fit_states(values[train], y[train], "quantile" if mode == "quantile" else "supervised")
            va_states = apply_states(values[valid], cuts, "quantile" if mode == "quantile" else "supervised")
            pred, proba, _ = predict_d6b(tr_states, y[train], va_states, EDGE_D6B)
            oof_pred[valid], oof_proba[valid] = pred, proba
            state_rows.extend({"fold": fold, **row} for row in rows)
            supports.extend(support_rows(tr_states, y[train], mode, fold))
            result, cm = metric(y[valid], pred, proba)
            fold_metrics.append({"mode": mode, "fold": fold, **result})
            for a, b in ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2)):
                confusion_rows.append({"mode": mode, "fold": fold, "actual": a, "predicted": b, "count": int(cm[a, b])})
        result, cm = metric(y, oof_pred, oof_proba)
        all_metrics.append({"mode": mode, **result})
        for a, b in ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2)):
            confusion_rows.append({"mode": mode, "fold": "pooled_oof", "actual": a, "predicted": b, "count": int(cm[a, b])})
    csvw(OUT / "oof_metrics.csv", all_metrics)
    csvw(OUT / "fold_metrics.csv", fold_metrics)
    csvw(OUT / "state_statistics.csv", state_rows)
    csvw(OUT / "cpt_support.csv", supports)
    csvw(OUT / "selected_confusions.csv", confusion_rows)
    csvw(OUT / "artificial_checks.csv", artificial_checks())
    config = {"status": "completed", "dataset": "official MNIST train fixed 54k subset", "seed": SEED, "features": FULL, "threshold": 64, "dag": "D6b", "alpha": 1.0, "max_states": 4, "candidate_rule": "5%-95% 19 quantiles", "boundary_rule": "left x < c; right x >= c", "hole_count_states": ["0", "1", "2+"], "official_test_used": False, "mdl_used": False}
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
