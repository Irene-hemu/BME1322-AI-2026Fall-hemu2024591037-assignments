"""Tests for feature extraction and the discrete Bayesian network."""

from __future__ import annotations

import unittest

import numpy as np

import bayes_net
from bayes_net import BayesNetClassifier, DAG_PARENTS, FEATURE_NAMES, extract_features
from bayes_net_v0_5 import extract_v05_continuous


def synthetic_images(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    images = np.zeros((n, 28, 28), dtype=np.uint8)
    labels = np.arange(n) % 2
    for i in range(n):
        if labels[i] == 0:
            row = int(rng.integers(6, 22))
            images[i, row:row + 2, 5:23] = 255
        else:
            col = int(rng.integers(6, 22))
            images[i, 5:23, col:col + 2] = 255
        if i % 3 == 0:
            images[i, 9:19, 9:11] = 255
            images[i, 9:11, 9:19] = 255
    return images, labels


class FeatureTest(unittest.TestCase):
    def test_feature_count_and_finiteness(self) -> None:
        images, _ = synthetic_images()
        values = extract_v05_continuous(images)
        self.assertEqual(values.shape, (len(images), len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(values).all())

    def test_hole_position_on_ring(self) -> None:
        ring = np.zeros((28, 28), dtype=np.uint8)
        ring[6:22, 6:22] = 255
        ring[9:19, 9:19] = 0
        values = extract_v05_continuous(ring[None])
        hole_y = values[0, FEATURE_NAMES.index("largest_hole_centroid_y")]
        self.assertGreaterEqual(hole_y, 0.0)
        self.assertLessEqual(hole_y, 1.0)

    def test_discrete_extract_features_shape_and_range(self) -> None:
        images, _ = synthetic_images()
        discrete = extract_features(images)
        self.assertEqual(discrete.shape, (len(images), 12))
        self.assertTrue(np.issubdtype(discrete.dtype, np.integer))
        self.assertTrue(discrete.min() >= 0)
        self.assertTrue(discrete.max() <= 4)

    def test_accepts_flattened_input(self) -> None:
        images, _ = synthetic_images(4)
        flat = images.reshape(len(images), -1)
        np.testing.assert_allclose(extract_v05_continuous(flat), extract_v05_continuous(images))

    def test_v05_continuous_shape_and_finiteness(self) -> None:
        images, _ = synthetic_images()
        values = extract_v05_continuous(images)
        self.assertEqual(values.shape, (len(images), len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(values).all())


class DagTest(unittest.TestCase):
    def test_each_node_has_at_most_one_feature_parent(self) -> None:
        for child, parents in DAG_PARENTS.items():
            self.assertLessEqual(len(parents), 1)
            self.assertTrue(0 <= child < len(FEATURE_NAMES))
            for parent in parents:
                self.assertTrue(0 <= parent < len(FEATURE_NAMES))

    def test_dag_is_acyclic(self) -> None:
        graph = {node: [] for node in range(len(FEATURE_NAMES))}
        for child, parents in DAG_PARENTS.items():
            for parent in parents:
                graph[parent].append(child)
        seen: set[int] = set()
        active: set[int] = set()

        def visit(node: int) -> None:
            self.assertNotIn(node, active, "cycle in DAG")
            if node in seen:
                return
            active.add(node)
            for child in graph[node]:
                visit(child)
            active.remove(node)
            seen.add(node)

        for node in graph:
            visit(node)


class BayesNetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.images, cls.labels = synthetic_images(60)
        cls.model = BayesNetClassifier(alpha=1.0).fit(cls.images, cls.labels)

    def test_predict_shapes_and_labels(self) -> None:
        predictions = self.model.predict(self.images)
        self.assertEqual(predictions.shape, (len(self.images),))
        self.assertTrue(set(np.unique(predictions)).issubset({0, 1}))

    def test_predict_proba_is_normalized(self) -> None:
        probabilities = self.model.predict_proba(self.images)
        self.assertEqual(probabilities.shape, (len(self.images), 10))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertTrue(np.all(probabilities >= 0))

    def test_cpt_rows_are_normalized(self) -> None:
        for log_probabilities in self.model._model.log_probs_:
            probabilities = np.exp(log_probabilities)
            np.testing.assert_allclose(probabilities.sum(axis=2), 1.0)

    def test_backoff_cpt_rows_are_normalized(self) -> None:
        model = BayesNetClassifier(alpha=1.0, backoff=50.0).fit(self.images, self.labels)
        for log_probabilities in model._model.log_probs_:
            probabilities = np.exp(log_probabilities)
            np.testing.assert_allclose(probabilities.sum(axis=2), 1.0)

    def test_discretizer_states_within_budget(self) -> None:
        states = self.model.extract_features(self.images)
        self.assertEqual(states.shape, (len(self.images), 12))
        self.assertLessEqual(int(states.max()) + 1, 5)

    def test_accepts_flattened_input(self) -> None:
        flat = self.images.reshape(len(self.images), -1)
        np.testing.assert_array_equal(self.model.predict(flat), self.model.predict(self.images))

    def test_rejects_invalid_alpha(self) -> None:
        with self.assertRaises(ValueError):
            BayesNetClassifier(alpha=0)

    def test_rejects_invalid_state_budget(self) -> None:
        with self.assertRaises(ValueError):
            BayesNetClassifier(max_states=6)

    def test_prediction_before_fit_fails(self) -> None:
        with self.assertRaises(RuntimeError):
            BayesNetClassifier().predict(self.images)

    def test_public_feature_names(self) -> None:
        self.assertEqual(len(bayes_net.FEATURE_NAMES), 12)
        self.assertEqual(len(bayes_net.DAG_EDGES), 6)


if __name__ == "__main__":
    unittest.main()
