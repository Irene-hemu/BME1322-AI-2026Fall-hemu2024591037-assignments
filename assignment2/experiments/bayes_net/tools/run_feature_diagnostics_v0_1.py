"""Run first-round feature diagnostics without training a classifier."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
OUT_DIR = ROOT / "experiments" / "bayes_net" / "feature_diagnostics_v0_1"
FIG_DIR = OUT_DIR / "visualizations"
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(DATA_DIR))
sys.path.insert(0, str(SRC_DIR))

from mnist_loader import _read_idx  # noqa: E402
from bayes_net_features import FEATURE_NAMES, extract_continuous_features  # noqa: E402


def rank_average(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    starts = np.r_[0, np.flatnonzero(sorted_x[1:] != sorted_x[:-1]) + 1]
    ends = np.r_[starts[1:], len(x)]
    ranks = np.empty(len(x), dtype=float)
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
    return ranks


def spearman_matrix(values: np.ndarray) -> np.ndarray:
    ranks = np.column_stack([rank_average(values[:, j]) for j in range(values.shape[1])])
    return np.corrcoef(ranks, rowvar=False)


def conditional_mi_matrix(discrete: np.ndarray, labels: np.ndarray) -> np.ndarray:
    k = discrete.shape[1]
    result = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(i + 1, k):
            total = 0.0
            for label in np.unique(labels):
                mask = labels == label
                a, b = discrete[mask, i], discrete[mask, j]
                _, ca = np.unique(a, return_counts=True)
                _, cb = np.unique(b, return_counts=True)
                pairs, cp = np.unique(np.column_stack((a, b)), axis=0, return_counts=True)
                n = len(a)
                for pair, count in zip(pairs, cp):
                    pa = ca[np.unique(a, return_inverse=True)[0][mask[mask]][0]] if False else None
                    p_x = np.count_nonzero(a == pair[0]) / n
                    p_y = np.count_nonzero(b == pair[1]) / n
                    p_xy = count / n
                    total += (n / len(labels)) * p_xy * np.log2(p_xy / (p_x * p_y))
            result[i, j] = result[j, i] = total
    return result


def quantile_config(train_values: np.ndarray) -> dict[str, object]:
    config: dict[str, object] = {}
    for j, name in enumerate(FEATURE_NAMES[:9]):
        cuts = np.quantile(train_values[:, j], [1 / 3, 2 / 3]).tolist()
        config[name] = {"kind": "continuous", "cutpoints": cuts, "n_states": 3}
    config["hole_count"] = {"kind": "categorical", "n_states": 4}
    return config


def discretize(values: np.ndarray, config: dict[str, object]) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.int64)
    for j, name in enumerate(FEATURE_NAMES):
        spec = config[name]
        if spec["kind"] == "categorical":
            out[:, j] = np.minimum(values[:, j].astype(np.int64), 3)
        else:
            out[:, j] = np.digitize(values[:, j], np.asarray(spec["cutpoints"]))
    return out


def write_matrix(path: Path, names: tuple[str, ...], matrix: np.ndarray, first_name: str = "feature") -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([first_name, *names])
        for name, row in zip(names, matrix):
            writer.writerow([name, *[f"{x:.8f}" for x in row]])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_all = _read_idx(DATA_DIR / "train-images-idx3-ubyte.gz")
    y_all = _read_idx(DATA_DIR / "train-labels-idx1-ubyte.gz").astype(np.int64)
    train_idx = np.load(DATA_DIR / "splits" / "train_indices.npy")
    val_idx = np.load(DATA_DIR / "splits" / "validation_indices.npy")
    if np.intersect1d(train_idx, val_idx).size:
        raise ValueError("train and validation indices overlap")
    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    cont_train = extract_continuous_features(X_train)
    cont_val = extract_continuous_features(X_val)
    config = quantile_config(cont_train)
    disc_train = discretize(cont_train, config)
    disc_val = discretize(cont_val, config)

    np.savez_compressed(OUT_DIR / "feature_arrays.npz", continuous_train=cont_train, continuous_validation=cont_val,
                        discrete_train=disc_train, discrete_validation=disc_val,
                        y_train=y_train, y_validation=y_val)
    (OUT_DIR / "feature_config.json").write_text(json.dumps({"version": "v0.1-quantile", "source": "training_subset_only", "features": config}, ensure_ascii=False, indent=2), encoding="utf-8")

    quantiles = [0, .01, .05, .25, .5, .75, .95, .99, 1]
    with (OUT_DIR / "continuous_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["feature", "mean", "std", "min", "max", *[f"q{int(q*100):02d}" for q in quantiles]])
        for j, name in enumerate(FEATURE_NAMES):
            w.writerow([name, np.mean(cont_train[:, j]), np.std(cont_train[:, j]), np.min(cont_train[:, j]), np.max(cont_train[:, j]), *np.quantile(cont_train[:, j], quantiles)])

    with (OUT_DIR / "state_coverage.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split", "feature", "state", "count", "proportion", "flag"])
        for split, data, labels in (("train", disc_train, y_train), ("validation", disc_val, y_val)):
            for j, name in enumerate(FEATURE_NAMES):
                n_states = 4 if name == "hole_count" else 3
                for state in range(n_states):
                    count = int(np.count_nonzero(data[:, j] == state)); prop = count / len(data)
                    flag = "empty" if count == 0 else ("low_global_count" if count < 100 else "")
                    w.writerow([split, name, state, count, prop, flag])
    with (OUT_DIR / "state_coverage_by_digit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["split", "digit", "feature", "state", "count", "within_digit_proportion"])
        for split, data, labels in (("train", disc_train, y_train), ("validation", disc_val, y_val)):
            for label in range(10):
                label_mask = labels == label
                label_count = int(np.count_nonzero(label_mask))
                for j, name in enumerate(FEATURE_NAMES):
                    n_states = 4 if name == "hole_count" else 3
                    for state in range(n_states):
                        count = int(np.count_nonzero(label_mask & (data[:, j] == state)))
                        w.writerow([split, label, name, state, count, count / label_count])

    write_matrix(OUT_DIR / "spearman_continuous.csv", FEATURE_NAMES, spearman_matrix(cont_train))
    write_matrix(OUT_DIR / "conditional_mi_discrete.csv", FEATURE_NAMES, conditional_mi_matrix(disc_train, y_train))

    fig, axes = plt.subplots(5, 2, figsize=(12, 18)); axes = axes.ravel()
    for j, name in enumerate(FEATURE_NAMES):
        axes[j].hist(cont_train[:, j], bins=30, color="#4472c4", alpha=.8)
        axes[j].set_title(name); axes[j].set_xlabel("value"); axes[j].set_ylabel("count")
    fig.tight_layout(); fig.savefig(FIG_DIR / "continuous_distributions_overall.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(5, 2, figsize=(12, 18)); axes = axes.ravel()
    for j, name in enumerate(FEATURE_NAMES):
        axes[j].boxplot([cont_train[y_train == label, j] for label in range(10)], labels=list(range(10)), showfliers=False)
        axes[j].set_title(name); axes[j].set_xlabel("digit"); axes[j].set_ylabel("value")
    fig.tight_layout(); fig.savefig(FIG_DIR / "continuous_distributions_by_digit.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, matrix, title in zip(axes, (spearman_matrix(cont_train), conditional_mi_matrix(disc_train, y_train)), ("Spearman", "Conditional MI")):
        im = ax.imshow(matrix, cmap="coolwarm" if title == "Spearman" else "viridis"); ax.set_title(title); ax.set_xticks(range(10), FEATURE_NAMES, rotation=90); ax.set_yticks(range(10), FEATURE_NAMES); fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "feature_relationships.png", dpi=150); plt.close(fig)

    report = {"status": "completed", "data": {"source": str(DATA_DIR), "train_samples": len(train_idx), "validation_samples": len(val_idx), "official_test_used": False, "split_metadata": json.loads((DATA_DIR / "splits" / "split_metadata.json").read_text(encoding="utf-8"))}, "discretization": {"fit_on": "training_subset", "validation_reused_training_thresholds": True, "config": config}, "outputs": {"npz": "feature_arrays.npz", "csv": ["continuous_summary.csv", "state_coverage.csv", "state_coverage_by_digit.csv", "spearman_continuous.csv", "conditional_mi_discrete.csv"], "figures": [p.name for p in FIG_DIR.glob("*.png")]}, "issues": ["experiments/bayes_net/split_config.json is stale and says validation_size=10000; actual split_metadata.json and index files specify 54000/6000", "Matplotlib emitted a deprecation warning for boxplot labels; output generation succeeded"]}
    (OUT_DIR / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
