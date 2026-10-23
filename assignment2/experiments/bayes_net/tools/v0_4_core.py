"""Shared, leakage-safe V0.4 experiment core.

The module keeps the V0.2/V0.3 protocol fixed:

* 54,000-image training subset from the frozen split index file;
* stratified 3-fold OOF with seed 2024591037;
* discretisation cut points fitted only on the training folds;
* one feature parent at most (Y is always the other parent);
* Laplace smoothing with alpha=1.0.

The Fayyad-Irani MDL discretiser is a vectorised reimplementation of the
V0.3-04 variant (forced root split, globally weighted interval gain,
2..max_states states).  It is included here so V0.4 experiments do not depend
on importing a script whose globals contain V0.3 paths.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
FEATURE_MATRIX = ROOT / "experiments" / "bayes_net" / "v0_2" / "feature_pool_diagnostics" / "feature_matrix.npz"
COMMON = ROOT / "experiments" / "bayes_net" / "common"
V04 = ROOT / "experiments" / "bayes_net" / "v0_4"
SEED = 2024591037


def _ensure_paths() -> None:
    for path in (DATA, COMMON):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def load_base() -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return (55-column base features, names, images, labels, sample_index)."""
    _ensure_paths()
    from mnist_loader import _read_idx

    z = np.load(FEATURE_MATRIX, allow_pickle=True)
    base = z["values"].astype(np.float64)
    labels = z["labels"].astype(np.int64)
    names = [str(value) for value in z["feature_names"]]
    sample_index = z["sample_index"]
    images = _read_idx(DATA / "train-images-idx3-ubyte.gz")[sample_index]
    return base, names, images, labels, sample_index


def load_official_train() -> tuple[np.ndarray, np.ndarray]:
    _ensure_paths()
    from mnist_loader import _read_idx

    images = _read_idx(DATA / "train-images-idx3-ubyte.gz")
    labels = _read_idx(DATA / "train-labels-idx1-ubyte.gz")
    return images, labels


def load_official_test() -> tuple[np.ndarray, np.ndarray]:
    _ensure_paths()
    from mnist_loader import _read_idx

    images = _read_idx(DATA / "t10k-images-idx3-ubyte.gz")
    labels = _read_idx(DATA / "t10k-labels-idx1-ubyte.gz")
    return images, labels


def folds(y: np.ndarray) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    parts: list[list[int]] = [[] for _ in range(3)]
    for digit in range(10):
        indices = np.flatnonzero(y == digit)
        rng.shuffle(indices)
        for fold, part in enumerate(np.array_split(indices, 3)):
            parts[fold].extend(part.tolist())
    return [np.array(sorted(part)) for part in parts]


# ---------------------------------------------------------------------------
# Discretisation
# ---------------------------------------------------------------------------

def _entropy_from_counts(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log2(p)))


def _entropy_rows(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=1, keepdims=True)
    p = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    return -np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0), axis=1)


def _best_candidate(x: np.ndarray, y: np.ndarray) -> dict | None:
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    n = len(xs)
    if n < 2:
        return None
    onehot = np.zeros((n, 10), dtype=np.float64)
    onehot[np.arange(n), ys] += 1.0
    cumulative = np.cumsum(onehot, axis=0)
    total = cumulative[-1]
    valid = np.flatnonzero(xs[:-1] != xs[1:])
    if len(valid) == 0:
        return None
    left = cumulative[valid]
    right = total - left
    n1 = (valid + 1).astype(np.float64)
    n2 = n - n1
    h0 = _entropy_from_counts(total)
    h1 = _entropy_rows(left)
    h2 = _entropy_rows(right)
    gains = h0 - (n1 * h1 + n2 * h2) / n
    k = int(np.count_nonzero(total))
    k1 = np.count_nonzero(left, axis=1)
    k2 = np.count_nonzero(right, axis=1)
    delta = np.log2(3.0 ** k - 2.0) - (k * h0 - k1 * h1 - k2 * h2)
    mdl = (np.log2(n - 1.0) + delta) / n
    accepted = gains > mdl
    best_index = int(np.argmax(gains))
    return {
        "threshold": float((xs[valid[best_index]] + xs[valid[best_index] + 1]) / 2.0),
        "gain": float(gains[best_index]),
        "mdl": float(mdl[best_index]),
        "accepted": bool(accepted[best_index]),
        "n": int(n),
    }


def _mdl_edges(x: np.ndarray, y: np.ndarray, max_states: int) -> tuple[list[float], list[dict]]:
    root = _best_candidate(x, y)
    events: list[dict] = []
    if root is None:
        return [], [{"event": "constant_feature", "n": int(len(x))}]
    if not root["accepted"]:
        root["forced"] = True
        root["accepted"] = True
        events.append({"event": "forced_minimum_split", **root})
    else:
        events.append({"event": "mdl_accepted", **root})
    edges = [root["threshold"]]
    while len(edges) < max_states - 1:
        bounds = [-np.inf] + sorted(edges) + [np.inf]
        best = None
        for lower, upper in zip(bounds[:-1], bounds[1:]):
            mask = (x > lower) & (x <= upper)
            if int(mask.sum()) <= 1:
                continue
            candidate = _best_candidate(x[mask], y[mask])
            if candidate is None or not candidate["accepted"]:
                continue
            score = float(mask.sum()) / len(x) * candidate["gain"]
            if best is None or score > best[0]:
                best = (score, candidate, lower, upper)
        if best is None:
            break
        _, candidate, lower, upper = best
        edges.append(candidate["threshold"])
        events.append({"event": "mdl_accepted", **candidate, "interval_left": lower, "interval_right": upper})
    return sorted(set(edges)), events


def fit_mdl(values: np.ndarray, y: np.ndarray, categorical: set[int] | None = None,
            max_states: int = 4) -> tuple[np.ndarray, list[np.ndarray], list[dict]]:
    categorical = categorical or set()
    states = np.zeros_like(values, dtype=np.int64)
    cuts: list[np.ndarray] = []
    logs: list[dict] = []
    for j in range(values.shape[1]):
        if j in categorical:
            cut = np.array([0.5, 1.5])
            encoded = np.minimum(values[:, j], 2).astype(np.int64)
            events = [{"event": "fixed_categorical"}]
        else:
            edge_list, events = _mdl_edges(values[:, j], y, max_states)
            cut = np.asarray(edge_list, dtype=float)
            encoded = np.searchsorted(cut, values[:, j], side="right").astype(np.int64)
        states[:, j] = encoded
        cuts.append(cut)
        counts = np.bincount(encoded, minlength=int(encoded.max()) + 1)
        logs.append({
            "feature_index": j,
            "state_count": int(encoded.max() + 1),
            "cutpoints": json.dumps(cut.tolist()),
            "state_counts": json.dumps([int(v) for v in counts]),
            "events": json.dumps(events, ensure_ascii=False),
        })
    return states, cuts, logs


def apply_mdl(values: np.ndarray, cuts: list[np.ndarray], categorical: set[int] | None = None) -> np.ndarray:
    categorical = categorical or set()
    states = np.zeros_like(values, dtype=np.int64)
    for j, cut in enumerate(cuts):
        if j in categorical:
            states[:, j] = np.minimum(values[:, j], 2).astype(np.int64)
        else:
            states[:, j] = np.searchsorted(cut, values[:, j], side="right").astype(np.int64)
    return states


def fit_quantile(values: np.ndarray, q: int = 4, categorical: set[int] | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
    categorical = categorical or set()
    states = np.zeros_like(values, dtype=np.int64)
    cuts: list[np.ndarray] = []
    for j in range(values.shape[1]):
        if j in categorical:
            cut = np.array([0.5, 1.5])
            states[:, j] = np.minimum(values[:, j], 2).astype(np.int64)
        else:
            cut = np.unique(np.quantile(values[:, j], np.linspace(1 / q, 1 - 1 / q, q - 1)))
            states[:, j] = np.searchsorted(cut, values[:, j], side="right").astype(np.int64)
        cuts.append(cut)
    return states, cuts


def apply_quantile(values: np.ndarray, cuts: list[np.ndarray], categorical: set[int] | None = None) -> np.ndarray:
    categorical = categorical or set()
    states = np.zeros_like(values, dtype=np.int64)
    for j, cut in enumerate(cuts):
        if j in categorical:
            states[:, j] = np.minimum(values[:, j], 2).astype(np.int64)
        else:
            states[:, j] = np.searchsorted(cut, values[:, j], side="right").astype(np.int64)
    return states


# ---------------------------------------------------------------------------
# Bayesian network
# ---------------------------------------------------------------------------

def fit_predict_bn(train_states: np.ndarray, train_y: np.ndarray, valid_states: np.ndarray,
                   parents: dict[int, list[int]], n_states: list[int],
                   alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Fit CPTs on the training fold and score the validation fold.

    ``parents`` maps a feature index to at most one feature parent index.
    Y is implicitly the first parent of every feature.
    """
    n_features = train_states.shape[1]
    prior = (np.bincount(train_y, minlength=10) + alpha) / (len(train_y) + 10 * alpha)
    score = np.tile(np.log(prior), (len(valid_states), 1))
    support = []
    for j in range(n_features):
        parent_list = parents.get(j, [])
        if len(parent_list) > 1:
            raise ValueError("V0.4 allows at most one feature parent per node")
        parent_index = parent_list[0] if parent_list else None
        child_k = int(max(n_states[j], train_states[:, j].max() + 1, valid_states[:, j].max() + 1))
        parent_k = int(max(n_states[parent_index], train_states[:, parent_index].max() + 1,
                           valid_states[:, parent_index].max() + 1)) if parent_index is not None else 1
        train_parent = train_states[:, parent_index] if parent_index is not None else np.zeros(len(train_y), dtype=np.int64)
        valid_parent = valid_states[:, parent_index] if parent_index is not None else np.zeros(len(valid_states), dtype=np.int64)
        flat = (train_y * parent_k + train_parent) * child_k + train_states[:, j]
        counts = np.bincount(flat, minlength=10 * parent_k * child_k).reshape(10, parent_k, child_k).astype(np.float64)
        probs = (counts + alpha) / (counts.sum(axis=2, keepdims=True) + child_k * alpha)
        score += np.log(probs[:, valid_parent, valid_states[:, j]]).T
        for p in range(parent_k):
            class_counts = counts[:, p, :].sum(axis=1).astype(int)
            support.append({
                "feature_index": j,
                "parent_index": -1 if parent_index is None else int(parent_index),
                "parent_state": int(p),
                "child_states": child_k,
                "parent_states": parent_k,
                "condition_total": int(counts[:, p, :].sum()),
                "class_counts": json.dumps([int(v) for v in class_counts]),
                "zero_support_classes": int(np.sum(class_counts == 0)),
                "low_support_classes_lt5": int(np.sum((class_counts > 0) & (class_counts < 5))),
                "zero_child_cells": int(np.sum(counts[:, p, :] == 0)),
            })
    shifted = score - score.max(axis=1, keepdims=True)
    proba = np.exp(shifted)
    proba /= proba.sum(axis=1, keepdims=True)
    return np.argmax(score, axis=1), proba, support


def edge_dict(edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    parents: dict[int, list[int]] = {}
    for parent, child in edges:
        if parent == child:
            raise ValueError("self edge")
        if child in parents:
            raise ValueError("V0.4 uses at most one feature parent per child")
        parents[child] = [parent]
    return parents


def validate_edges(edges: list[tuple[int, int]], n_features: int) -> bool:
    parents = {node: [] for node in range(n_features)}
    try:
        parents = edge_dict(edges)
    except ValueError:
        return False
    graph = {node: [] for node in range(n_features)}
    for child, parent_list in parents.items():
        for parent in parent_list:
            graph[parent].append(child)
    seen: set[int] = set()
    active: set[int] = set()

    def visit(node: int) -> bool:
        if node in active:
            return False
        if node in seen:
            return True
        active.add(node)
        for child in graph[node]:
            if not visit(child):
                return False
        active.remove(node)
        seen.add(node)
        return True

    return all(visit(node) for node in range(n_features))


# ---------------------------------------------------------------------------
# Metrics and diagnostics
# ---------------------------------------------------------------------------

def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict:
    cm = np.zeros((10, 10), dtype=int)
    for actual, predicted in zip(y, pred):
        cm[actual, predicted] += 1
    precision, recall, f1 = [], [], []
    for c in range(10):
        tp = cm[c, c]
        p = tp / (cm[:, c].sum() or 1)
        r = tp / (cm[c].sum() or 1)
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return {
        "accuracy": float(np.mean(pred == y)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "log_loss": float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-300, 1)))),
    }, cm


def collision_rows(states: np.ndarray, y: np.ndarray, pairs=((2, 3), (2, 5), (3, 5))) -> list[dict]:
    rows = []
    for left, right in pairs:
        mask = np.isin(y, (left, right))
        groups: dict[tuple[int, ...], list[int]] = {}
        for index in np.flatnonzero(mask):
            key = tuple(int(v) for v in states[index])
            groups.setdefault(key, []).append(int(index))
        shared = [members for members in groups.values() if {int(y[i]) for i in members} == {left, right}]
        shared_count = sum(len(members) for members in shared)
        denominator = int(np.sum(y == left) + np.sum(y == right))
        rows.append({
            "pair": f"{left}vs{right}",
            "shared_vectors": len(shared),
            "shared_sample_count": shared_count,
            "shared_sample_fraction": shared_count / denominator if denominator else 0.0,
            "denominator": denominator,
        })
    return rows


def mutual_information(states: np.ndarray, y: np.ndarray) -> float:
    table = np.zeros((int(states.max()) + 1, 10), dtype=float)
    for state, label in zip(states, y):
        table[int(state), int(label)] += 1
    total = table.sum()
    if total == 0:
        return 0.0
    p = table / total
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log2(p[nz] / (px @ py)[nz])))


def conditional_mi(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> float:
    value = 0.0
    for c in range(10):
        mask = y == c
        if mask.sum() > 1:
            value += float(mask.mean()) * mutual_information(a[mask], b[mask])
    return value
