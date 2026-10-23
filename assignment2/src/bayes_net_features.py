"""Continuous and discrete hand-crafted features for the small Bayesian network.

The public assignment wrapper lives in ``bayes_net.py``.  This module keeps
feature extraction and discretisation reusable for diagnostics and ablations.
"""

from __future__ import annotations

from collections import deque
from typing import Mapping, Sequence

import numpy as np


FEATURE_NAMES = (
    "top_density", "middle_density", "bottom_density",
    "left_density", "middle_column_density", "right_density",
    "aspect_ratio", "vertical_symmetry_error", "horizontal_symmetry_error",
    "hole_count",
)


def _as_images(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 2 and X.shape[1] == 784:
        X = X.reshape(-1, 28, 28)
    if X.ndim != 3 or X.shape[1:] != (28, 28):
        raise ValueError("X must have shape (n_samples, 784) or (n_samples, 28, 28)")
    return X


def _count_holes(image: np.ndarray) -> int:
    """Count enclosed background components using 4-neighbour connectivity."""
    background = ~image
    seen = np.zeros_like(background, dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for r in range(28):
        for c in (0, 27):
            if background[r, c] and not seen[r, c]:
                seen[r, c] = True
                q.append((r, c))
    for c in range(28):
        for r in (0, 27):
            if background[r, c] and not seen[r, c]:
                seen[r, c] = True
                q.append((r, c))
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 28 and 0 <= nc < 28 and background[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                q.append((nr, nc))

    holes = 0
    for r in range(28):
        for c in range(28):
            if not background[r, c] or seen[r, c]:
                continue
            holes += 1
            seen[r, c] = True
            q.append((r, c))
            while q:
                cr, cc = q.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < 28 and 0 <= nc < 28 and background[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        q.append((nr, nc))
    return holes


def extract_continuous_features(X: np.ndarray, threshold: float = 128.0) -> np.ndarray:
    """Return the ten continuous/count features used by the initial candidate model."""
    images = _as_images(X)
    binary = images >= threshold
    result = np.zeros((len(images), len(FEATURE_NAMES)), dtype=np.float64)
    result[:, 0] = binary[:, :9].mean(axis=(1, 2))
    result[:, 1] = binary[:, 9:19].mean(axis=(1, 2))
    result[:, 2] = binary[:, 19:].mean(axis=(1, 2))
    result[:, 3] = binary[:, :, :9].mean(axis=(1, 2))
    result[:, 4] = binary[:, :, 9:19].mean(axis=(1, 2))
    result[:, 5] = binary[:, :, 19:].mean(axis=(1, 2))

    for i, image in enumerate(binary):
        rows, cols = np.where(image)
        if len(rows) == 0:
            continue
        result[i, 6] = (cols.max() - cols.min() + 1) / (rows.max() - rows.min() + 1)
        result[i, 7] = np.mean(image != image[:, ::-1])
        result[i, 8] = np.mean(image != image[::-1, :])
        result[i, 9] = _count_holes(image)
    return result


class FeatureDiscretizer:
    """Discretise continuous features with an explicit, serialisable configuration."""

    def __init__(self, config: Mapping[str, object] | None = None):
        self.config = dict(config or default_feature_config())

    def transform(self, continuous: np.ndarray) -> np.ndarray:
        values = np.asarray(continuous, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("continuous features must have shape (n_samples, 10)")
        output = np.zeros_like(values, dtype=np.int64)
        for j, name in enumerate(FEATURE_NAMES):
            spec = self.config[name]
            if spec["kind"] == "categorical":
                output[:, j] = np.minimum(values[:, j].astype(np.int64), int(spec["n_states"]) - 1)
            else:
                output[:, j] = np.digitize(values[:, j], np.asarray(spec["cutpoints"], dtype=float))
        return output


def default_feature_config() -> dict[str, dict[str, object]]:
    """Initial configuration; thresholds are provisional until training diagnostics select them."""
    config: dict[str, dict[str, object]] = {}
    for name in FEATURE_NAMES[:6]:
        config[name] = {"kind": "continuous", "cutpoints": [0.10, 0.25], "n_states": 3}
    config["aspect_ratio"] = {"kind": "continuous", "cutpoints": [0.75, 1.25], "n_states": 3}
    config["vertical_symmetry_error"] = {"kind": "continuous", "cutpoints": [0.20, 0.40], "n_states": 3}
    config["horizontal_symmetry_error"] = {"kind": "continuous", "cutpoints": [0.20, 0.40], "n_states": 3}
    config["hole_count"] = {"kind": "categorical", "n_states": 3}
    return config


def extract_features(X: np.ndarray, config: Mapping[str, object] | None = None) -> np.ndarray:
    """Assignment-facing function: raw images -> fixed discrete feature matrix."""
    continuous = extract_continuous_features(X)
    return FeatureDiscretizer(config).transform(continuous)
