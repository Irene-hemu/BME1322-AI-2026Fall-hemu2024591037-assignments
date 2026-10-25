"""V0.5 submission-facing model: 12 hand-designed features, MDL states, Laplace CPTs.

The feature set and DAG are hand-designed from the V0.4 error analysis and
fixed before evaluation.  The set keeps seven V0.4 nodes and adds four V0.5
measurements (stroke-end distribution, significant-hole position, left
vertical coverage) plus one contour slope from the V0.4 candidate pool.

Everything here is NumPy-only and label-free at feature-extraction time.  The
MDL cut points, class prior and CPTs are fitted inside ``fit``.  Hierarchical
backoff is available as an option; the frozen V0.5 configuration uses plain
Laplace smoothing (``backoff=0``) because it won the final inner comparison.
"""

from __future__ import annotations

import numpy as np

from bayes_net_features_v0_4 import (
    FEATURE_NAMES as V04_FEATURE_NAMES,
    THRESHOLD,
    extract_v04_continuous,
)
from bayes_net_features_v0_5 import (
    NEW_FEATURE_NAMES,
    extract_v05_new_continuous,
)

MAX_STATES = 5
ALPHA_DEFAULT = 1.0
BACKOFF_DEFAULT = 0.0

FEATURE_NAMES = (
    "endpoint_bottom_share",
    "vertical_runs_middle",
    "endpoint_mean_y",
    "left_vertical_coverage",
    "waist_ratio",
    "lower_right_bulge",
    "upper_left_bulge",
    "horizontal_runs_bottom",
    "upper_horizontal_gradient_share",
    "largest_hole_centroid_y",
    "upper_right_slope",
    "lower_left_bulge",
)

# Feature index -> list of feature parents.  Y is always the root parent.
DAG_PARENTS: dict[int, list[int]] = {
    0: [9],    # endpoint_bottom_share | Y, largest_hole_centroid_y
    4: [6],    # waist_ratio | Y, upper_left_bulge
    5: [3],    # lower_right_bulge | Y, left_vertical_coverage
    7: [3],    # horizontal_runs_bottom | Y, left_vertical_coverage
    9: [1],    # largest_hole_centroid_y | Y, vertical_runs_middle
    11: [4],   # lower_left_bulge | Y, waist_ratio
}

DAG_EDGES = (
    ("largest_hole_centroid_y", "endpoint_bottom_share"),
    ("upper_left_bulge", "waist_ratio"),
    ("left_vertical_coverage", "lower_right_bulge"),
    ("left_vertical_coverage", "horizontal_runs_bottom"),
    ("vertical_runs_middle", "largest_hole_centroid_y"),
    ("waist_ratio", "lower_left_bulge"),
)


def _as_images(X: np.ndarray) -> np.ndarray:
    values = np.asarray(X)
    if values.ndim == 2 and values.shape[1] == 784:
        values = values.reshape(-1, 28, 28)
    if values.ndim != 3 or values.shape[1:] != (28, 28):
        raise ValueError("X must have shape (n_samples, 784) or (n_samples, 28, 28)")
    return values


def _upper_right_slope(images: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Quadratic slope of the upper-half right boundary, V0.4 definition."""
    output = np.zeros(len(images), dtype=np.float64)
    for i, image in enumerate(images):
        binary = image >= threshold
        rows_all, cols_all = np.where(binary)
        if len(rows_all) == 0:
            continue
        r0, r1 = int(rows_all.min()), int(rows_all.max())
        c0, c1 = int(cols_all.min()), int(cols_all.max())
        width = float(max(1, c1 - c0 + 1))
        height = r1 - r0 + 1
        start = r0
        stop = min(max(r0 + int(round(0.5 * height)), r0 + 1), r1 + 1)
        rows = np.flatnonzero(binary[start:stop].any(axis=1)) + start
        positions, right = [], []
        for row in rows:
            columns = np.flatnonzero(binary[row])
            if len(columns):
                right.append((columns[-1] - c0) / width)
                positions.append((row - start) / max(1, stop - start - 1))
        if len(positions) < 3 or np.ptp(positions) == 0:
            continue
        coefficients = np.polyfit(np.asarray(positions), np.asarray(right), 2)
        output[i] = float(coefficients[1])
    return output


def extract_v05_continuous(X: np.ndarray) -> np.ndarray:
    """Return the 12 continuous V0.5 features in ``FEATURE_NAMES`` order."""
    images = _as_images(X)
    v04 = extract_v04_continuous(images)
    v04_index = {name: index for index, name in enumerate(V04_FEATURE_NAMES)}
    new = extract_v05_new_continuous(images)
    new_index = {name: index for index, name in enumerate(NEW_FEATURE_NAMES)}
    slope = _upper_right_slope(images)

    columns = []
    for name in FEATURE_NAMES:
        if name in v04_index:
            columns.append(v04[:, v04_index[name]])
        elif name in new_index:
            columns.append(new[:, new_index[name]])
        elif name == "upper_right_slope":
            columns.append(slope)
        else:
            raise KeyError(f"no extractor for {name}")
    return np.column_stack(columns)


# ---------------------------------------------------------------------------
# Fayyad-Irani MDL discretisation (same variant as V0.4)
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
    best = int(np.argmax(gains))
    return {
        "threshold": float((xs[valid[best]] + xs[valid[best] + 1]) / 2.0),
        "gain": float(gains[best]),
        "accepted": bool(gains[best] > mdl[best]),
        "n": int(n),
    }


def _mdl_edges(x: np.ndarray, y: np.ndarray, max_states: int = MAX_STATES) -> list[float]:
    root = _best_candidate(x, y)
    if root is None:
        return []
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
                best = (score, candidate)
        if best is None:
            break
        edges.append(best[1]["threshold"])
    return sorted(set(edges))


class MDLDiscretizer:
    """Per-feature MDL discretiser fitted on labelled training data."""

    def __init__(self, max_states: int = MAX_STATES, categorical: set[int] | None = None):
        if max_states < 2 or max_states > 5:
            raise ValueError("max_states must be between 2 and 5")
        self.max_states = int(max_states)
        self.categorical = set(categorical or ())
        self.cutpoints_: list[np.ndarray] = []
        self.state_counts_: list[int] = []
        self.fitted_ = False

    def fit(self, continuous: np.ndarray, y: np.ndarray) -> "MDLDiscretizer":
        values = np.asarray(continuous, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("continuous features have the wrong shape")
        if len(values) != len(y) or len(y) == 0:
            raise ValueError("X and y must have the same non-zero length")
        self.cutpoints_, self.state_counts_ = [], []
        for j in range(values.shape[1]):
            if j in self.categorical:
                cut = np.array([0.5, 1.5])
                states = np.minimum(values[:, j], 2).astype(np.int64)
            else:
                cut = np.asarray(_mdl_edges(values[:, j], y, self.max_states), dtype=np.float64)
                states = np.searchsorted(cut, values[:, j], side="right").astype(np.int64)
            self.cutpoints_.append(cut)
            self.state_counts_.append(int(states.max()) + 1 if len(states) else 1)
        self.fitted_ = True
        return self

    def transform(self, continuous: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("discretizer must be fitted first")
        values = np.asarray(continuous, dtype=np.float64)
        states = np.zeros((len(values), len(FEATURE_NAMES)), dtype=np.int64)
        for j in range(len(FEATURE_NAMES)):
            if j in self.categorical:
                states[:, j] = np.minimum(values[:, j], 2).astype(np.int64)
            else:
                states[:, j] = np.searchsorted(self.cutpoints_[j], values[:, j], side="right")
        return states


# ---------------------------------------------------------------------------
# Bayesian network with hierarchical backoff
# ---------------------------------------------------------------------------

class BayesNetV05:
    """Discrete Bayesian network with Y as root and six feature edges."""

    def __init__(self, alpha: float = ALPHA_DEFAULT, max_states: int = MAX_STATES,
                 backoff: float = BACKOFF_DEFAULT):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a positive finite number")
        if not np.isfinite(backoff) or backoff < 0:
            raise ValueError("backoff must be non-negative and finite")
        self.alpha = float(alpha)
        self.max_states = int(max_states)
        self.backoff = float(backoff)
        self.discretizer_: MDLDiscretizer | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.log_probs_: list[np.ndarray] = []
        self.n_states_: list[int] = []
        self.parents_ = {j: list(DAG_PARENTS.get(j, [])) for j in range(len(FEATURE_NAMES))}
        self.fitted_ = False

    def _encode(self, X: np.ndarray) -> np.ndarray:
        continuous = extract_v05_continuous(X)
        return self.discretizer_.transform(continuous)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesNetV05":
        continuous = extract_v05_continuous(X)
        y = np.asarray(y, dtype=np.int64)
        if y.ndim != 1 or len(y) != len(continuous) or len(y) == 0:
            raise ValueError("y must be a non-empty 1-D array aligned with X")
        self.discretizer_ = MDLDiscretizer(max_states=self.max_states).fit(continuous, y)
        states = self.discretizer_.transform(continuous)
        self.class_log_prior_ = np.log(
            (np.bincount(y, minlength=10) + self.alpha) / (len(y) + 10.0 * self.alpha)
        )
        self.log_probs_ = []
        self.n_states_ = []
        for j in range(len(FEATURE_NAMES)):
            parent_list = self.parents_[j]
            parent_index = parent_list[0] if parent_list else None
            child_k = int(max(states[:, j].max() + 1, 2))
            parent_k = int(max(states[:, parent_index].max() + 1, 2)) if parent_index is not None else 1
            train_parent = states[:, parent_index] if parent_index is not None else np.zeros(len(y), dtype=np.int64)
            flat = (y * parent_k + train_parent) * child_k + states[:, j]
            counts = np.bincount(flat, minlength=10 * parent_k * child_k).reshape(10, parent_k, child_k).astype(np.float64)
            p_cond = (counts + self.alpha) / (counts.sum(axis=2, keepdims=True) + child_k * self.alpha)
            if self.backoff > 0.0:
                # Marginal P(child | y): sum over parent states, normalised per class.
                p_marg = ((counts.sum(axis=1) + self.alpha)
                          / (counts.sum(axis=(1, 2))[:, None] + child_k * self.alpha))
                condition_n = counts.sum(axis=(0, 2))
                lam = condition_n / (condition_n + self.backoff)
                probs = lam[None, :, None] * p_cond + (1.0 - lam)[None, :, None] * p_marg[:, None, :]
            else:
                probs = p_cond
            self.log_probs_.append(np.log(probs))
            self.n_states_.append(child_k)
        self.fitted_ = True
        return self

    def joint_log_scores(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("model must be fitted first")
        states = self._encode(X)
        scores = np.tile(self.class_log_prior_, (len(states), 1))
        for j in range(len(FEATURE_NAMES)):
            parent_list = self.parents_[j]
            parent_states = states[:, parent_list[0]] if parent_list else np.zeros(len(states), dtype=np.int64)
            scores += self.log_probs_[j][:, parent_states, states[:, j]].T
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.joint_log_scores(X), axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.joint_log_scores(X)
        shifted = scores - scores.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def extract_features(X: np.ndarray,
                     discretizer: "MDLDiscretizer | BayesNetV05 | None" = None) -> np.ndarray:
    """Return a discrete 12-column feature matrix.

    ``discretizer`` may be a fitted ``MDLDiscretizer`` or a fitted
    ``BayesNetV05``; either way the supervised MDL cut points fitted during
    ``fit`` are reused, so the states match the classifier's own encoding.
    Without ``discretizer`` a 5-quantile unsupervised encoder is fitted on the
    supplied matrix for inspection only; the classifier always passes its own
    fitted discretizer.
    """
    continuous = extract_v05_continuous(X)
    if discretizer is not None:
        if isinstance(discretizer, BayesNetV05):
            discretizer = discretizer.discretizer_
        if not isinstance(discretizer, MDLDiscretizer):
            raise TypeError(
                "discretizer must be an MDLDiscretizer, a fitted BayesNetV05, or None"
            )
        return discretizer.transform(continuous)
    states = np.zeros_like(continuous, dtype=np.int64)
    for j in range(len(FEATURE_NAMES)):
        cut = np.unique(np.quantile(continuous[:, j], [0.2, 0.4, 0.6, 0.8]))
        states[:, j] = np.searchsorted(cut, continuous[:, j], side="right")
    return states


__all__ = [
    "FEATURE_NAMES", "DAG_PARENTS", "DAG_EDGES", "MAX_STATES",
    "extract_v05_continuous", "MDLDiscretizer", "BayesNetV05", "extract_features",
]
