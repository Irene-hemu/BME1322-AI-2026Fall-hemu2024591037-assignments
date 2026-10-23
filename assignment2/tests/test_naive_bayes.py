"""Tests for the NumPy Bernoulli Naive Bayes implementation."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from naive_bayes import NaiveBayesClassifier


ROOT = Path(__file__).resolve().parents[1]
MNIST_DIR = ROOT / "assignment2-data" / "assignment2-data" / "mnist"


class NaiveBayesClassifierTest(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.array(
            [[0, 0, 0, 255], [0, 0, 255, 255], [255, 255, 0, 0], [255, 255, 255, 0]],
            dtype=np.uint8,
        )
        self.y = np.array([0, 0, 1, 1])

    def test_fit_and_predict_separable_data(self) -> None:
        classifier = NaiveBayesClassifier().fit(self.X, self.y)
        np.testing.assert_array_equal(classifier.predict(self.X), self.y)

    def test_predict_proba_is_normalized(self) -> None:
        classifier = NaiveBayesClassifier().fit(self.X, self.y)
        probabilities = classifier.predict_proba(self.X)
        self.assertEqual(probabilities.shape, (4, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

    def test_laplace_smoothing_avoids_zero_and_one(self) -> None:
        classifier = NaiveBayesClassifier(alpha=1.0).fit(self.X, self.y)
        self.assertTrue(np.all(classifier.feature_prob_ > 0))
        self.assertTrue(np.all(classifier.feature_prob_ < 1))

    def test_accepts_28_by_28_images(self) -> None:
        images = np.zeros((2, 28, 28), dtype=np.uint8)
        images[1, 10:18, 10:18] = 255
        classifier = NaiveBayesClassifier().fit(images, np.array([0, 1]))
        self.assertEqual(classifier.n_features_in_, 784)
        self.assertEqual(classifier.predict(images).shape, (2,))

    def test_rejects_invalid_alpha(self) -> None:
        with self.assertRaises(ValueError):
            NaiveBayesClassifier(alpha=0)

    def test_rejects_mismatched_sample_counts(self) -> None:
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit(self.X, self.y[:2])

    def test_rejects_different_feature_count_at_prediction(self) -> None:
        classifier = NaiveBayesClassifier().fit(self.X, self.y)
        with self.assertRaises(ValueError):
            classifier.predict(np.zeros((1, 3)))

    def test_prediction_before_fit_fails(self) -> None:
        with self.assertRaises(RuntimeError):
            NaiveBayesClassifier().predict(self.X)


class MnistSmokeTest(unittest.TestCase):
    @unittest.skipUnless(MNIST_DIR.exists(), "MNIST data is not available")
    def test_small_mnist_training_run(self) -> None:
        loader_path = MNIST_DIR / "mnist_loader.py"
        spec = importlib.util.spec_from_file_location("mnist_loader", loader_path)
        loader = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(loader)

        X_train, y_train, X_test, _ = loader.load_mnist(MNIST_DIR)
        classifier = NaiveBayesClassifier().fit(X_train[:1000], y_train[:1000])
        predictions = classifier.predict(X_test[:100])
        probabilities = classifier.predict_proba(X_test[:100])
        self.assertEqual(predictions.shape, (100,))
        self.assertEqual(probabilities.shape, (100, 10))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
