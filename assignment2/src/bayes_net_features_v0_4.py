"""Final V0.4 feature set, discretisation and CPT helpers.

This module is the submission-facing implementation of the V0.4 Bayesian
network.  It contains only NumPy code; SciPy is used for Sobel filtering and
connected-component labelling when it is installed, with a NumPy fallback so
that ``requirements.txt`` can stay at NumPy alone.

Feature order (12 nodes, each discretised into 2-5 states)::

    upper_horizontal_gradient_share
    lower_horizontal_gradient_share
    vertical_runs_middle
    horizontal_runs_top
    horizontal_runs_bottom
    hole_count
    largest_hole_bbox_ratio
    upper_left_bulge
    upper_right_bulge
    lower_left_bulge
    lower_right_bulge
    waist_ratio

The first seven are the structural features retained from V0.2; the four
signed bulges separate the left and right contour deviations that V0.2
combined into one number; ``waist_ratio`` is the middle-band width relative to
the wider of the top and bottom bands.  All measurements are computed at
``pixel >= 64`` and normalised by the foreground bounding box.

No label is used by feature extraction.  Supervised discretisation (the
Fayyad-Irani MDL variant, 2-5 states) and CPT estimation happen inside
``BayesNetV04.fit``.
"""

from __future__ import annotations

import os
from collections import deque
from typing import Mapping

import numpy as np

THRESHOLD = 64.0
MAX_STATES = 5
ALPHA_DEFAULT = 1.0

FEATURE_NAMES = (
    "upper_horizontal_gradient_share",
    "lower_horizontal_gradient_share",
    "vertical_runs_middle",
    "horizontal_runs_top",
    "horizontal_runs_bottom",
    "hole_count",
    "largest_hole_bbox_ratio",
    "upper_left_bulge",
    "upper_right_bulge",
    "lower_left_bulge",
    "lower_right_bulge",
    "waist_ratio",
)

# Feature index -> list of feature parents (Y is always the other parent).
DAG_PARENTS: Mapping[int, list[int]] = {
    6: [5],    # largest_hole_bbox_ratio | Y, hole_count
    4: [3],    # horizontal_runs_bottom | Y, horizontal_runs_top
    3: [0],    # horizontal_runs_top | Y, upper_horizontal_gradient_share
    11: [7],   # waist_ratio | Y, upper_left_bulge
    9: [1],    # lower_left_bulge | Y, lower_horizontal_gradient_share
    5: [2],    # hole_count | Y, vertical_runs_middle
}

DAG_EDGES = (
    ("hole_count", "largest_hole_bbox_ratio"),
    ("horizontal_runs_top", "horizontal_runs_bottom"),
    ("upper_horizontal_gradient_share", "horizontal_runs_top"),
    ("upper_left_bulge", "waist_ratio"),
    ("lower_horizontal_gradient_share", "lower_left_bulge"),
    ("vertical_runs_middle", "hole_count"),
)


def _as_images(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 2 and X.shape[1] == 784:
        X = X.reshape(-1, 28, 28)
    if X.ndim != 3 or X.shape[1:] != (28, 28):
        raise ValueError("X must have shape (n_samples, 784) or (n_samples, 28, 28)")
    return X


def _sobel_shares(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (upper, lower) horizontal-gradient share for each image."""
    n = len(images)
    upper = np.zeros(n, dtype=np.float64)
    lower = np.zeros(n, dtype=np.float64)
    use_scipy = os.environ.get("BAYESNET_NO_SCIPY", "0") != "1"
    if use_scipy:
        try:
            from scipy import ndimage  # type: ignore

            for i, image in enumerate(images.astype(np.float64)):
                gx = ndimage.sobel(image, axis=1, mode="reflect")
                gy = ndimage.sobel(image, axis=0, mode="reflect")
                magnitude = np.hypot(gx, gy)
                theta = (np.arctan2(gy, gx) + np.pi / 2.0) % np.pi
                bins = np.floor((theta + np.pi / 8.0) / (np.pi / 4.0)).astype(int) % 4
                for rows, target in ((slice(0, 14), upper), (slice(14, 28), lower)):
                    magnitude_region = magnitude[rows]
                    bins_region = bins[rows]
                    total = magnitude_region.sum()
                    target[i] = (magnitude_region[bins_region == 0].sum() / total) if total > 0 else 0.0
            return upper, lower
        except ImportError:
            pass

    for i, image in enumerate(images.astype(np.float64)):
        padded = np.pad(image, 1, mode="symmetric")
        gx = (padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:]
              - padded[:-2, :-2] - 2.0 * padded[1:-1, :-2] - padded[2:, :-2])
        gy = (padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
              - padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:])
        magnitude = np.hypot(gx, gy)
        theta = (np.arctan2(gy, gx) + np.pi / 2.0) % np.pi
        bins = np.floor((theta + np.pi / 8.0) / (np.pi / 4.0)).astype(int) % 4
        for rows, target in ((slice(0, 14), upper), (slice(14, 28), lower)):
            magnitude_region = magnitude[rows]
            bins_region = bins[rows]
            total = magnitude_region.sum()
            target[i] = (magnitude_region[bins_region == 0].sum() / total) if total > 0 else 0.0
    return upper, lower


def _runs(vector: np.ndarray) -> int:
    return int(np.count_nonzero((vector[1:] > 0) & (vector[:-1] == 0)) + (vector[0] > 0))


def _hole_stats(binary: np.ndarray) -> tuple[int, float]:
    """Return (hole_count, largest_hole_area / foreground_bbox_area)."""
    background = ~binary
    seen = np.zeros_like(background, dtype=bool)
    rows, cols = background.shape
    queue: deque[tuple[int, int]] = deque()
    for r in range(rows):
        for c in (0, cols - 1):
            if background[r, c] and not seen[r, c]:
                seen[r, c] = True
                queue.append((r, c))
    for c in range(cols):
        for r in (0, rows - 1):
            if background[r, c] and not seen[r, c]:
                seen[r, c] = True
                queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and background[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                queue.append((nr, nc))

    largest = 0
    count = 0
    for r in range(rows):
        for c in range(cols):
            if not background[r, c] or seen[r, c]:
                continue
            count += 1
            seen[r, c] = True
            queue.append((r, c))
            area = 0
            while queue:
                cr, cc = queue.popleft()
                area += 1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and background[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        queue.append((nr, nc))
            largest = max(largest, area)

    foreground_rows, foreground_cols = np.where(binary)
    if len(foreground_rows) == 0 or count == 0:
        return count, 0.0
    box_width = int(foreground_cols.max() - foreground_cols.min() + 1)
    box_height = int(foreground_rows.max() - foreground_rows.min() + 1)
    return count, float(largest / max(1, box_width * box_height))


def _bulge_and_waist(binary: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return (upper_left, upper_right, lower_left, lower_right, waist) values."""
    foreground_rows, foreground_cols = np.where(binary)
    if len(foreground_rows) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    r0, r1 = int(foreground_rows.min()), int(foreground_rows.max())
    c0, c1 = int(foreground_cols.min()), int(foreground_cols.max())
    height = r1 - r0 + 1
    width = c1 - c0 + 1
    norm_width = float(max(1, width))

    valid_rows = np.flatnonzero(binary[r0:r1 + 1].any(axis=1)) + r0
    left = np.asarray([np.flatnonzero(binary[row])[0] for row in valid_rows], dtype=float)
    right = np.asarray([np.flatnonzero(binary[row])[-1] for row in valid_rows], dtype=float)

    if len(valid_rows) >= 6:
        groups = np.array_split(np.arange(len(valid_rows)), 6)
        left_bands = [float(np.median(left[group])) if len(group) else 0.0 for group in groups]
        right_bands = [float(np.median(right[group])) if len(group) else 0.0 for group in groups]
        upper_left = ((left_bands[0] + left_bands[2]) / 2.0 - left_bands[1]) / norm_width
        upper_right = (right_bands[1] - (right_bands[0] + right_bands[2]) / 2.0) / norm_width
        lower_left = ((left_bands[3] + left_bands[5]) / 2.0 - left_bands[4]) / norm_width
        lower_right = (right_bands[4] - (right_bands[3] + right_bands[5]) / 2.0) / norm_width
    else:
        upper_left = upper_right = lower_left = lower_right = 0.0

    def band_span(start_fraction: float, stop_fraction: float) -> float:
        start = r0 + int(round(start_fraction * height))
        stop = r0 + int(round(stop_fraction * height))
        start = min(max(start, r0), r1)
        stop = min(max(stop, start + 1), r1 + 1)
        values = []
        for row in range(start, stop):
            columns = np.flatnonzero(binary[row])
            values.append(float(columns[-1] - columns[0] + 1) if len(columns) else 0.0)
        return float(np.median(values)) if values else 0.0

    top_span = band_span(0.0, 1.0 / 6.0)
    bottom_span = band_span(5.0 / 6.0, 1.0)
    mid_span = band_span(5.0 / 12.0, 7.0 / 12.0)
    waist = mid_span / max(top_span, bottom_span, 1.0)
    return float(upper_left), float(upper_right), float(lower_left), float(lower_right), float(waist)


def extract_v04_continuous(X: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Extract the 12 continuous/count features used by the final V0.4 model."""
    images = _as_images(X)
    n = len(images)
    upper_share, lower_share = _sobel_shares(images)
    output = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    for i, image in enumerate(images):
        binary = image >= threshold
        output[i, 0] = upper_share[i]
        output[i, 1] = lower_share[i]
        output[i, 2] = float(np.mean([_runs(binary[:, c]) for c in (13, 14, 15)]))
        output[i, 3] = float(np.mean([_runs(binary[r, :]) for r in (4, 5, 6)]))
        output[i, 4] = float(np.mean([_runs(binary[r, :]) for r in (22, 23, 24)]))
        holes, largest_ratio = _hole_stats(binary)
        output[i, 5] = float(holes)
        output[i, 6] = largest_ratio
        upper_left, upper_right, lower_left, lower_right, waist = _bulge_and_waist(binary)
        output[i, 7] = upper_left
        output[i, 8] = upper_right
        output[i, 9] = lower_left
        output[i, 10] = lower_right
        output[i, 11] = waist
    return output


# ---------------------------------------------------------------------------
# Supervised discretisation (Fayyad-Irani MDL variant, 2..5 states)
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
        self.categorical = set(categorical or {5})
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
# Bayesian network with the frozen D6-waist structure
# ---------------------------------------------------------------------------

class BayesNetV04:
    """Discrete Bayesian network with Y as root and six feature-to-feature edges."""

    def __init__(self, alpha: float = ALPHA_DEFAULT, max_states: int = MAX_STATES):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a positive finite number")
        self.alpha = float(alpha)
        self.max_states = int(max_states)
        self.discretizer_: MDLDiscretizer | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.log_probs_: list[np.ndarray] = []
        self.n_states_: list[int] = []
        self.parents_ = {j: list(DAG_PARENTS.get(j, [])) for j in range(len(FEATURE_NAMES))}
        self.fitted_ = False

    def _encode(self, X: np.ndarray) -> np.ndarray:
        continuous = extract_v04_continuous(X)
        return self.discretizer_.transform(continuous)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesNetV04":
        continuous = extract_v04_continuous(X)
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
            probabilities = (counts + self.alpha) / (counts.sum(axis=2, keepdims=True) + child_k * self.alpha)
            self.log_probs_.append(np.log(probabilities))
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
            if parent_list:
                parent_states = states[:, parent_list[0]]
            else:
                parent_states = np.zeros(len(states), dtype=np.int64)
            scores += self.log_probs_[j][:, parent_states, states[:, j]].T
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.joint_log_scores(X), axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.joint_log_scores(X)
        shifted = scores - scores.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def extract_features(X: np.ndarray, discretizer: MDLDiscretizer | None = None) -> np.ndarray:
    """Return a discrete 12-column feature matrix.

    With no ``discretizer`` argument, a 5-quantile unsupervised discretiser is
    fitted on the supplied matrix.  Passing the classifier's fitted
    discretizer keeps training and test encodings identical.
    """
    continuous = extract_v04_continuous(X)
    if discretizer is not None:
        return discretizer.transform(continuous)
    states = np.zeros_like(continuous, dtype=np.int64)
    for j, name in enumerate(FEATURE_NAMES):
        if name == "hole_count":
            states[:, j] = np.minimum(continuous[:, j], 2).astype(np.int64)
        else:
            cut = np.unique(np.quantile(continuous[:, j], [0.2, 0.4, 0.6, 0.8]))
            states[:, j] = np.searchsorted(cut, continuous[:, j], side="right")
    return states


__all__ = [
    "THRESHOLD", "MAX_STATES", "FEATURE_NAMES", "DAG_PARENTS", "DAG_EDGES",
    "extract_v04_continuous", "MDLDiscretizer", "BayesNetV04", "extract_features",
]
