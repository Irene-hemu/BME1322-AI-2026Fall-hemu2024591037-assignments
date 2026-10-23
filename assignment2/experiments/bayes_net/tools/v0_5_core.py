"""Leakage-safe V0.5 experiment helpers.

The module reuses the frozen V0.4 data split and MDL discretiser, and adds the
three pieces the V0.5 study needs:

* fixed-configuration evaluation helpers for the hand-designed model;
* optional rare-state merging and hierarchical backoff smoothing, both aimed
  at the sparse-CPT problem of 5-state parents;
* feature-set scoring from cached per-feature log-likelihoods so the inner
  search stays cheap enough to run inside every outer fold.

Nothing here reads the official 10k test set.  Every fitted object (cut
points, CPT, selection) is estimated from the samples passed to it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from v0_4_core import fit_mdl, apply_mdl  # noqa: E402

SEED = 2024591037


# ---------------------------------------------------------------------------
# Discretisation with rare-state merging
# ---------------------------------------------------------------------------

def _merge_rare_cuts(values: np.ndarray, cuts: list[float], min_count: int) -> list[float]:
    cuts = sorted(float(cut) for cut in cuts)
    while cuts:
        edges = [-np.inf] + cuts + [np.inf]
        counts = [
            int(np.count_nonzero((values > low) & (values <= high)))
            for low, high in zip(edges[:-1], edges[1:])
        ]
        smallest = int(np.argmin(counts))
        if counts[smallest] >= min_count:
            break
        if smallest == 0:
            cuts.pop(0)
        elif smallest == len(counts) - 1:
            cuts.pop(-1)
        elif counts[smallest - 1] <= counts[smallest + 1]:
            cuts.pop(smallest - 1)
        else:
            cuts.pop(smallest)
    return cuts


def fit_mdl_merge(values: np.ndarray, y: np.ndarray, categorical: set[int],
                  max_states: int = 5, min_fraction: float = 0.0):
    """Fit fold-local MDL cuts, optionally merging bins below ``min_fraction``."""
    if min_fraction <= 0.0:
        return fit_mdl(values, y, categorical, max_states)

    min_count = max(2, int(round(min_fraction * len(y))))
    states = np.zeros_like(values, dtype=np.int64)
    cuts_out: list[np.ndarray] = []
    logs: list[dict] = []
    for j in range(values.shape[1]):
        if j in categorical:
            cut = np.array([0.5, 1.5])
            encoded = np.minimum(values[:, j], 2).astype(np.int64)
        else:
            _, raw_cuts, _ = fit_mdl(values[:, [j]], y, set(), max_states)
            cut_list = _merge_rare_cuts(values[:, j], list(raw_cuts[0]), min_count)
            cut = np.asarray(cut_list, dtype=float)
            encoded = np.searchsorted(cut, values[:, j], side="right").astype(np.int64)
        states[:, j] = encoded
        cuts_out.append(cut)
        counts = np.bincount(encoded, minlength=int(encoded.max()) + 1)
        logs.append({
            "feature_index": j,
            "state_count": int(encoded.max() + 1),
            "cutpoints": json.dumps(cut.tolist()),
            "state_counts": json.dumps([int(v) for v in counts]),
        })
    return states, cuts_out, logs


# ---------------------------------------------------------------------------
# CPT scoring with optional hierarchical backoff
# ---------------------------------------------------------------------------

def fit_predict_bn_v05(train_states: np.ndarray, train_y: np.ndarray,
                       valid_states: np.ndarray, parents: dict[int, list[int]],
                       n_states: list[int], alpha: float = 1.0,
                       backoff: float = 0.0):
    """Fit CPTs on a training block and score a validation block.

    ``backoff`` > 0 blends each parent-conditioned CPT with the marginal
    child CPT: ``lambda * P(child | y, parent) + (1-lambda) * P(child | y)``
    with ``lambda = n_condition / (n_condition + backoff)``.  Sparse parent
    conditions therefore fall back to the marginal instead of relying on a
    few observations plus Laplace mass.
    """
    n_features = train_states.shape[1]
    if len(n_states) != n_features:
        raise ValueError("n_states must have one entry per state column")
    prior = (np.bincount(train_y, minlength=10) + alpha) / (len(train_y) + 10.0 * alpha)
    score = np.tile(np.log(prior), (len(valid_states), 1))
    support = []
    for j in range(n_features):
        parent_list = parents.get(j, [])
        if len(parent_list) > 1:
            raise ValueError("V0.5 allows at most one feature parent per node")
        parent_index = parent_list[0] if parent_list else None
        child_k = int(max(n_states[j], train_states[:, j].max() + 1, valid_states[:, j].max() + 1))
        parent_k = int(max(n_states[parent_index], train_states[:, parent_index].max() + 1,
                           valid_states[:, parent_index].max() + 1)) if parent_index is not None else 1
        train_parent = train_states[:, parent_index] if parent_index is not None else np.zeros(len(train_y), dtype=np.int64)
        valid_parent = valid_states[:, parent_index] if parent_index is not None else np.zeros(len(valid_states), dtype=np.int64)
        flat = (train_y * parent_k + train_parent) * child_k + train_states[:, j]
        counts = np.bincount(flat, minlength=10 * parent_k * child_k).reshape(10, parent_k, child_k).astype(np.float64)
        p_cond = (counts + alpha) / (counts.sum(axis=2, keepdims=True) + child_k * alpha)
        if backoff > 0.0:
            # Marginal P(child | y): sum over parent states, normalised per class.
            p_marg = ((counts.sum(axis=1) + alpha)
                      / (counts.sum(axis=(1, 2))[:, None] + child_k * alpha))
            condition_n = counts.sum(axis=(0, 2))
            lam = condition_n / (condition_n + backoff)
            probs = lam[None, :, None] * p_cond + (1.0 - lam)[None, :, None] * p_marg[:, None, :]
        else:
            probs = p_cond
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


# ---------------------------------------------------------------------------
# Fixed hand-specified DAG helpers
# ---------------------------------------------------------------------------

def edge_dict(edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    parents: dict[int, list[int]] = {}
    for parent, child in edges:
        if parent == child or child in parents:
            raise ValueError("invalid edge set")
        parents[child] = [parent]
    return parents
