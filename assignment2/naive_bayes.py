"""Bernoulli Naive Bayes classifier for binarized MNIST images."""

from __future__ import annotations

import numpy as np


class NaiveBayesClassifier:
    """Bernoulli Naive Bayes implemented with NumPy."""

    def __init__(self, alpha: float = 1.0, threshold: float = 128.0) -> None:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a positive finite number")
        if not np.isfinite(threshold):
            raise ValueError("threshold must be finite")

        self.alpha = float(alpha)
        self.threshold = float(threshold)
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.feature_prob_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def _prepare_X(self, X: np.ndarray, *, fitting: bool = False) -> np.ndarray:
        X_array = np.asarray(X)
        if X_array.ndim == 3:
            if X_array.shape[1:] != (28, 28):
                raise ValueError("3-D X must have shape (n_samples, 28, 28)")
            X_array = X_array.reshape(X_array.shape[0], -1)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2-D feature matrix or 28 x 28 images")
        if X_array.shape[0] == 0 or X_array.shape[1] == 0:
            raise ValueError("X must contain at least one sample and one feature")
        if not np.issubdtype(X_array.dtype, np.number):
            raise ValueError("X must contain numeric values")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        if fitting:
            self.n_features_in_ = X_array.shape[1]
        elif self.n_features_in_ is not None and X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_array.shape[1]} features, but the classifier expects "
                f"{self.n_features_in_}"
            )
        return (X_array > self.threshold).astype(np.float64)

    def _check_is_fitted(self) -> None:
        if self.classes_ is None or self.class_log_prior_ is None or self.feature_prob_ is None:
            raise RuntimeError("The classifier must be fitted before prediction")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NaiveBayesClassifier":
        """Estimate class priors and per-class Bernoulli probabilities."""
        X_binary = self._prepare_X(X, fitting=True)
        y_array = np.asarray(y)
        if y_array.ndim != 1:
            raise ValueError("y must be a 1-D array")
        if y_array.shape[0] != X_binary.shape[0]:
            raise ValueError("X and y must contain the same number of samples")

        self.classes_, encoded_y = np.unique(y_array, return_inverse=True)
        class_counts = np.bincount(encoded_y).astype(np.float64)
        n_classes = len(self.classes_)
        n_samples, n_features = X_binary.shape

        class_prior = (class_counts + self.alpha) / (n_samples + self.alpha * n_classes)
        self.class_log_prior_ = np.log(class_prior)

        feature_counts = np.zeros((n_classes, n_features), dtype=np.float64)
        np.add.at(feature_counts, encoded_y, X_binary)
        self.feature_prob_ = (feature_counts + self.alpha) / (
            class_counts[:, None] + 2.0 * self.alpha
        )
        return self

    def _joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        self._check_is_fitted()
        X_binary = self._prepare_X(X)
        log_present = np.log(self.feature_prob_)
        log_absent = np.log1p(-self.feature_prob_)
        return (
            X_binary @ log_present.T
            + (1.0 - X_binary) @ log_absent.T
            + self.class_log_prior_
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the most probable class for each sample."""
        scores = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return normalized posterior class probabilities."""
        scores = self._joint_log_likelihood(X)
        shifted_scores = scores - np.max(scores, axis=1, keepdims=True)
        probabilities = np.exp(shifted_scores)
        return probabilities / probabilities.sum(axis=1, keepdims=True)
