"""Regenerate three-state hole features and run fixed hand-feature NB ablations."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DIAG = ROOT / "experiments" / "bayes_net" / "feature_diagnostics_v0_1"
OUT = ROOT / "experiments" / "bayes_net" / "feature_nb_ablation_v0_1"
sys.path.insert(0, str(ROOT / "src"))
from bayes_net_features import FEATURE_NAMES  # noqa: E402


def discretize(values: np.ndarray, config: dict[str, object]) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.int64)
    for j, name in enumerate(FEATURE_NAMES):
        spec = config[name]
        if name == "hole_count":
            out[:, j] = np.minimum(values[:, j].astype(np.int64), 2)
        else:
            out[:, j] = np.digitize(values[:, j], np.asarray(spec["cutpoints"]))
    return out


def fit_predict_nb(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, alpha: float = 1.0):
    classes = np.arange(10)
    n_features = train_x.shape[1]
    state_counts = [3] * n_features
    priors = (np.bincount(train_y, minlength=10) + alpha) / (len(train_y) + 10 * alpha)
    probs = np.zeros((10, n_features, 3), dtype=float)
    for c in classes:
        mask = train_y == c
        for j in range(n_features):
            counts = np.bincount(train_x[mask, j], minlength=3)
            probs[c, j] = (counts + alpha) / (counts.sum() + alpha * state_counts[j])
    scores = np.log(priors)[None, :] + np.zeros((len(val_x), 10))
    for j in range(n_features):
        scores += np.log(probs[:, j, :][:, val_x[:, j]].T).T if False else 0
    scores = np.empty((len(val_x), 10), dtype=float)
    for c in classes:
        scores[:, c] = np.log(priors[c]) + sum(np.log(probs[c, j, val_x[:, j]]) for j in range(n_features))
    return np.argmax(scores, axis=1)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, np.ndarray]:
    cm = np.zeros((10, 10), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        cm[true, pred] += 1
    accuracy = float(np.mean(y_true == y_pred))
    f1 = []
    for c in range(10):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return accuracy, float(np.mean(f1)), cm


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = np.load(DIAG / "feature_arrays.npz")
    cfg = json.loads((DIAG / "feature_config.json").read_text(encoding="utf-8"))["features"]
    train_x = discretize(arrays["continuous_train"], cfg)
    val_x = discretize(arrays["continuous_validation"], cfg)
    train_y, val_y = arrays["y_train"], arrays["y_validation"]
    np.savez_compressed(DIAG / "feature_arrays.npz", continuous_train=arrays["continuous_train"], continuous_validation=arrays["continuous_validation"], discrete_train=train_x, discrete_validation=val_x, y_train=train_y, y_validation=val_y)

    cfg["hole_count"] = {"kind": "categorical", "n_states": 3, "states": ["0", "1", "2_or_more"]}
    (DIAG / "feature_config.json").write_text(json.dumps({"version": "v0.1-quantile-hole-3-state", "source": "training_subset_only", "features": cfg}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (DIAG / "state_coverage.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split", "feature", "state", "count", "proportion", "flag"])
        for split, data in (("train", train_x), ("validation", val_x)):
            for j, name in enumerate(FEATURE_NAMES):
                for state in range(3):
                    count = int(np.count_nonzero(data[:, j] == state)); prop = count / len(data)
                    w.writerow([split, name, state, count, prop, "empty" if count == 0 else ("low_global_count" if count < 100 else "")])

    with (DIAG / "state_coverage_by_digit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split", "digit", "feature", "state", "count", "within_digit_proportion"])
        for split, data, labels in (("train", train_x, train_y), ("validation", val_x, val_y)):
            for label in range(10):
                label_mask = labels == label
                label_count = int(np.count_nonzero(label_mask))
                for j, name in enumerate(FEATURE_NAMES):
                    for state in range(3):
                        count = int(np.count_nonzero(label_mask & (data[:, j] == state)))
                        w.writerow([split, label, name, state, count, count / label_count])

    # Conditional MI is estimated within the training subset, conditioned on digit.
    cmi = np.zeros((10, 10))
    for i in range(10):
        for j in range(i + 1, 10):
            value = 0.0
            for label in range(10):
                mask = train_y == label; a, b = train_x[mask, i], train_x[mask, j]; n = len(a)
                for x in range(3):
                    for y in range(3):
                        nxy = np.count_nonzero((a == x) & (b == y))
                        if nxy:
                            nx = np.count_nonzero(a == x); ny = np.count_nonzero(b == y)
                            value += n / len(train_y) * (nxy / n) * np.log2((nxy * n) / (nx * ny))
            cmi[i, j] = cmi[j, i] = value
    with (DIAG / "conditional_mi_discrete.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["feature", *FEATURE_NAMES])
        for name, row in zip(FEATURE_NAMES, cmi): w.writerow([name, *[f"{x:.8f}" for x in row]])

    groups = {"A_all_10": list(range(10)), "B_without_top_density": [i for i in range(10) if i != 0], "C_without_bottom_density": [i for i in range(10) if i != 2], "D_without_left_density": [i for i in range(10) if i != 3], "E_without_aspect_ratio": [i for i in range(10) if i != 6]}
    rows = []
    for name, indices in groups.items():
        pred = fit_predict_nb(train_x[:, indices], train_y, val_x[:, indices])
        accuracy, macro_f1, cm = metrics(val_y, pred)
        np.savetxt(OUT / f"confusion_matrix_{name}.csv", cm, delimiter=",", fmt="%d")
        rows.append([name, "+".join(FEATURE_NAMES[i] for i in indices), len(indices), accuracy, macro_f1])
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "features", "n_features", "accuracy", "macro_f1"]); w.writerows(rows)
    report = {"status": "completed", "classifier": "hand_feature_bernoulli_naive_bayes", "alpha": 1.0, "train_samples": len(train_y), "validation_samples": len(val_y), "official_test_used": False, "hole_states": ["0", "1", "2_or_more"], "experiments": [r[0] for r in rows], "outputs": ["metrics.csv", "confusion_matrix_A_all_10.csv", "confusion_matrix_B_without_top_density.csv", "confusion_matrix_C_without_bottom_density.csv", "confusion_matrix_D_without_left_density.csv", "confusion_matrix_E_without_aspect_ratio.csv"]}
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
