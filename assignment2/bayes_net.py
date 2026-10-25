"""Small hand-built discrete Bayesian network for the MNIST assignment.

V0.5 uses 12 hand-designed discrete features, a hand-designed DAG with
six feature-to-feature edges, Fayyad-Irani MDL discretisation (2-5 states)
and Laplace-smoothed CPTs.  Hierarchical
backoff is available as an option; the frozen model uses plain Laplace
smoothing.  The public interface follows the course protocol::

    BayesNetClassifier(alpha=1.0).fit(X, y).predict(X)

``X`` may be shape ``(n_samples, 784)`` or ``(n_samples, 28, 28)``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from bayes_net_v0_5 import (  # noqa: E402
    BACKOFF_DEFAULT,
    DAG_EDGES,
    DAG_PARENTS,
    FEATURE_NAMES,
    MAX_STATES,
    MDLDiscretizer,
    BayesNetV05,
    extract_features as _extract_features,
)

__all__ = ["BayesNetClassifier", "extract_features", "FEATURE_NAMES", "DAG_PARENTS", "DAG_EDGES"]


def extract_features(X, discretizer=None):
    """Extract the 12 discrete V0.5 features from raw 784-D images.

    ``discretizer`` may be a fitted ``BayesNetClassifier`` or a fitted
    ``MDLDiscretizer``; either way the supervised MDL cut points are reused,
    so the encoding matches the classifier.  Without it, a 5-quantile
    unsupervised discretiser is fitted on the supplied matrix, which is
    convenient for inspection but is not the classifier's supervised encoding.
    """
    if isinstance(discretizer, BayesNetClassifier):
        discretizer = discretizer.discretizer_
    return _extract_features(X, discretizer=discretizer)


class BayesNetClassifier:
    """Discrete Bayesian network with Y as root and six feature-to-feature edges."""

    def __init__(self, alpha: float = 1.0, max_states: int = MAX_STATES,
                 backoff: float = BACKOFF_DEFAULT):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a positive finite number")
        if not 2 <= int(max_states) <= 5:
            raise ValueError("max_states must be between 2 and 5")
        if not np.isfinite(backoff) or backoff < 0:
            raise ValueError("backoff must be non-negative and finite")
        self.alpha = float(alpha)
        self.max_states = int(max_states)
        self.backoff = float(backoff)
        self._model: BayesNetV05 | None = None
        self.feature_names_ = tuple(FEATURE_NAMES)
        self.dag_ = dict(DAG_PARENTS)

    def _check_fitted(self) -> None:
        if self._model is None or not self._model.fitted_:
            raise RuntimeError("The classifier must be fitted before prediction")

    def fit(self, X, y) -> "BayesNetClassifier":
        X_array = np.asarray(X)
        y_array = np.asarray(y)
        if X_array.ndim not in (2, 3):
            raise ValueError("X must be a 2-D (n, 784) or 3-D (n, 28, 28) array")
        if y_array.ndim != 1:
            raise ValueError("y must be a 1-D array")
        if len(X_array) != len(y_array) or len(y_array) == 0:
            raise ValueError("X and y must contain the same non-zero number of samples")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")
        self._model = BayesNetV05(
            alpha=self.alpha, max_states=self.max_states, backoff=self.backoff
        ).fit(X_array, y_array)
        return self

    def predict(self, X) -> np.ndarray:
        self._check_fitted()
        return self._model.predict(np.asarray(X))

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        return self._model.predict_proba(np.asarray(X))

    def joint_log_scores(self, X) -> np.ndarray:
        self._check_fitted()
        return self._model.joint_log_scores(np.asarray(X))

    @property
    def discretizer_(self) -> MDLDiscretizer:
        self._check_fitted()
        return self._model.discretizer_

    def extract_features(self, X) -> np.ndarray:
        self._check_fitted()
        return self._model._encode(np.asarray(X))
