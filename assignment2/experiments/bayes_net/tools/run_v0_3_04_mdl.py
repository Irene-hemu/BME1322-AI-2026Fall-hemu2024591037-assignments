from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
SRC = ROOT / "experiments" / "bayes_net" / "v0_2" / "feature_pool_diagnostics"
OUT = ROOT / "experiments" / "bayes_net" / "v0_3" / "discretization" / "v0_3_04_mdl"
COMMON = ROOT / "experiments" / "bayes_net" / "common"
TOOLS = ROOT / "experiments" / "bayes_net" / "tools"
sys.path[:0] = [str(DATA), str(COMMON), str(TOOLS)]
from mnist_loader import _read_idx  # noqa: E402
from features_v0_3 import v02_compatible_bulge  # noqa: E402
from run_ul_quantization_audit_v0_3_02 import EDGE_D6B, NAMES, folds, metric, predict_d6b, collision_rows  # noqa: E402
from run_v0_3_03_supervised_repair import fit_states, support_rows  # noqa: E402


FULL = ["global_horizontal_gradient_share", "upper_horizontal_gradient_share", "lower_horizontal_gradient_share", "vertical_runs_middle", "horizontal_runs_top", "horizontal_runs_bottom", "hole_count", "largest_hole_bbox_ratio", "longest_horizontal_run", "longest_vertical_run", "upper_lateral_bulge", "lower_lateral_bulge"]
SEED = 2024591037


def csvw(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields: fields.append(key)
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def entropy(y: np.ndarray) -> float:
    c = np.bincount(y, minlength=10); p = c[c > 0] / len(y)
    return float(-np.sum(p * np.log2(p))) if len(p) else 0.0


def mutual_information(z: np.ndarray, y: np.ndarray) -> float:
    table = np.zeros((int(z.max()) + 1, 10), dtype=float)
    for state, label in zip(z, y): table[int(state), int(label)] += 1
    p = table / table.sum(); px = p.sum(1, keepdims=True); py = p.sum(0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log2(p[nz] / (px @ py)[nz])))


@dataclass
class Cut:
    threshold: float
    gain: float
    mdl: float
    accepted: bool
    forced: bool
    n: int


def best_candidate(x: np.ndarray, y: np.ndarray) -> Cut | None:
    order = np.argsort(x, kind="mergesort"); xs, ys = x[order], y[order]
    if len(xs) < 2: return None
    total = np.bincount(ys, minlength=10).astype(float); left = np.zeros(10); h0 = entropy(y)
    best = None
    for i in range(len(xs) - 1):
        left[ys[i]] += 1
        if xs[i] == xs[i + 1] or not np.any(left) or np.all(left == total): continue
        right = total - left; n1 = i + 1; n2 = len(xs) - n1
        h1 = entropy(np.repeat(np.arange(10), left.astype(int))); h2 = entropy(np.repeat(np.arange(10), right.astype(int)))
        gain = h0 - (n1 * h1 + n2 * h2) / len(xs)
        k = int(np.count_nonzero(total)); k1 = int(np.count_nonzero(left)); k2 = int(np.count_nonzero(right))
        delta = np.log2(3 ** k - 2) - (k * h0 - k1 * h1 - k2 * h2)
        mdl = (np.log2(len(xs) - 1) + delta) / len(xs)
        threshold = float((xs[i] + xs[i + 1]) / 2.0)
        candidate = Cut(threshold, float(gain), float(mdl), bool(gain > mdl), False, len(xs))
        if best is None or (candidate.gain, -candidate.threshold) > (best.gain, -best.threshold): best = candidate
    return best


def mdl_edges(x: np.ndarray, y: np.ndarray, max_states: int = 4) -> tuple[np.ndarray, list[dict]]:
    root = best_candidate(x, y)
    events = []
    if root is None:
        return np.array([]), [{"event": "constant_feature", "n": len(x)}]
    if not root.accepted:
        root.forced = True; root.accepted = True; events.append({"event": "forced_minimum_split", "threshold": root.threshold, "gain": root.gain, "mdl": root.mdl, "n": root.n})
    else:
        events.append({"event": "mdl_accepted", "threshold": root.threshold, "gain": root.gain, "mdl": root.mdl, "n": root.n})
    edges = [root.threshold]
    while len(edges) < max_states - 1:
        bounds = [-np.inf] + sorted(edges) + [np.inf]; candidates = []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            mask = (x > lo) & (x <= hi); c = best_candidate(x[mask], y[mask]) if mask.sum() > 1 else None
            if c is not None and c.accepted:
                candidates.append((mask.sum() / len(x) * c.gain, c.threshold, c, lo, hi))
        if not candidates: break
        _, _, c, lo, hi = max(candidates, key=lambda z: (z[0], z[2].gain, -z[1]))
        edges.append(c.threshold); events.append({"event": "mdl_accepted", "threshold": c.threshold, "gain": c.gain, "global_gain": c.gain * c.n / len(x), "mdl": c.mdl, "n": c.n, "interval_left": lo, "interval_right": hi})
    return np.array(sorted(set(edges))), events


def mdl_fit(train_x: np.ndarray, train_y: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    states = np.zeros_like(train_x, dtype=int); cuts = []; logs = []
    for j, name in enumerate(NAMES):
        if name == "H":
            cp = np.array([0.5, 1.5]); z = np.minimum(train_x[:, j], 2).astype(int); events = [{"event": "fixed_hole_count"}]
        else:
            cp, events = mdl_edges(train_x[:, j], train_y); z = np.searchsorted(cp, train_x[:, j], side="right")
        states[:, j] = z; cuts.append(cp)
        counts = np.bincount(z, minlength=int(z.max()) + 1)
        logs.append({"feature": name, "state_count": int(z.max() + 1), "cutpoints": json.dumps(cp.tolist()), "state_counts": json.dumps([int(v) for v in counts]), "events": json.dumps(events, ensure_ascii=False)})
    return states, np.asarray(cuts, dtype=object), logs


def apply_mdl(x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    z = np.zeros_like(x, dtype=int)
    for j, name in enumerate(NAMES): z[:, j] = np.minimum(x[:, j], 2).astype(int) if name == "H" else np.searchsorted(cuts[j], x[:, j], side="right")
    return z


def checks() -> list[dict]:
    x = np.array([0., 0., 1., 1., 2., 3.]); y = np.array([0, 0, 1, 1, 1, 0])
    c = best_candidate(x, y); e, _ = mdl_edges(x, y)
    checks = [
        {"check": "duplicate_values_not_split", "passed": bool(len(e) and np.all(e != 0.0) and np.all(e != 1.0))},
        {"check": "threshold_equal_goes_right", "passed": bool(np.array_equal(np.searchsorted(np.array([1.5]), np.array([1.5]), side="right"), np.array([1])))},
        {"check": "gain_finite", "passed": bool(c is not None and np.isfinite(c.gain) and np.isfinite(c.mdl))},
        {"check": "state_limit", "passed": bool(len(e) <= 3)},
    ]
    return checks


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SRC / "feature_matrix.npz", allow_pickle=True); base = z["values"]; y = z["labels"].astype(int)
    names = [str(v) for v in z["feature_names"]]; images = _read_idx(DATA / "train-images-idx3-ubyte.gz")[z["sample_index"]]
    values = np.c_[base[:, [names.index(n) for n in FULL[:10]]], v02_compatible_bulge(images)]
    fs = folds(y); all_metrics = []; fold_metrics = []; stats = []; cpt = []; confusion = []; collision = []; mi_rows = []
    for mode in ("quantile", "repaired_supervised", "mdl"):
        pred_all = np.zeros(len(y), int); proba_all = np.zeros((len(y), 10))
        for fold, valid in enumerate(fs):
            train = np.setdiff1d(np.arange(len(y)), valid)
            if mode == "mdl": tr, cuts, logs = mdl_fit(values[train], y[train]); va = apply_mdl(values[valid], cuts)
            else: tr, cuts, logs = fit_states(values[train], y[train], "quantile" if mode == "quantile" else "supervised"); va = np.zeros_like(values[valid], int)
            if mode != "mdl":
                for j in range(len(NAMES)): va[:, j] = np.minimum(values[valid, j], 2).astype(int) if NAMES[j] == "H" else np.searchsorted(cuts[j], values[valid, j], side="right")
            p, pp, _ = predict_d6b(tr, y[train], va, EDGE_D6B); pred_all[valid], proba_all[valid] = p, pp
            result, cm = metric(y[valid], p, pp); fold_metrics.append({"mode": mode, "fold": fold, **result})
            for a, b in ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2)): confusion.append({"mode": mode, "fold": fold, "actual": a, "predicted": b, "count": int(cm[a, b])})
            for row in logs: stats.append({"mode": mode, "fold": fold, **row})
            cpt.extend({"mode": mode, "fold": fold, **row} for row in support_rows(tr, y[train], mode, fold))
        result, cm = metric(y, pred_all, proba_all); all_metrics.append({"mode": mode, **result})
        for a, b in ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2)): confusion.append({"mode": mode, "fold": "pooled_oof", "actual": a, "predicted": b, "count": int(cm[a, b])})
    # Reconstruct pooled OOF states for collision auditing without changing model fitting.
    for mode in ("quantile", "repaired_supervised", "mdl"):
        pooled = np.zeros_like(values, dtype=int)
        for fold, valid in enumerate(fs):
            train = np.setdiff1d(np.arange(len(y)), valid)
            if mode == "mdl": _, cuts, _ = mdl_fit(values[train], y[train]); pooled[valid] = apply_mdl(values[valid], cuts)
            else:
                _, cuts, _ = fit_states(values[train], y[train], "quantile" if mode == "quantile" else "supervised")
                for j in range(len(NAMES)): pooled[valid, j] = np.minimum(values[valid, j], 2).astype(int) if NAMES[j] == "H" else np.searchsorted(cuts[j], values[valid, j], side="right")
        collision.extend(collision_rows(pooled, y, mode))
        for j, name in enumerate(NAMES): mi_rows.append({"mode": mode, "feature": name, "mutual_information_bits": mutual_information(pooled[:, j], y)})
    csvw(OUT / "oof_metrics.csv", all_metrics); csvw(OUT / "fold_metrics.csv", fold_metrics); csvw(OUT / "feature_state_statistics.csv", stats); csvw(OUT / "cpt_support.csv", cpt); csvw(OUT / "selected_confusions.csv", confusion); csvw(OUT / "collision_summary.csv", collision); csvw(OUT / "feature_mutual_information.csv", mi_rows); csvw(OUT / "correctness_checks.csv", checks())
    cfg = {"status": "completed", "dataset": "official MNIST fixed 54k training subset", "seed": SEED, "features": FULL, "threshold": 64, "dag": "D6b", "alpha": 1.0, "max_states": 4, "candidate_rule": "midpoints of adjacent distinct values", "candidate_pruning": "none", "boundary": "x < t / x >= t", "mdl_variant": "forced root split; globally weighted accepted interval gain; max 4 states", "official_test_used": False}
    (OUT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__": main()
