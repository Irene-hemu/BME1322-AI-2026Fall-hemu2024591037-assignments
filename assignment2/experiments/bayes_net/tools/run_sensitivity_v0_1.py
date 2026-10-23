"""Run the five pre-specified D1 sensitivity experiments."""
from pathlib import Path
import csv, json, sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "assignment2-data/assignment2-data/mnist"
OUT = ROOT / "experiments/bayes_net/v0_1/sensitivity_v0_1"
FIG = OUT / "visualizations"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(DATA))
from mnist_loader import _read_idx
from bayes_net import BayesNetClassifier
from bayes_net_features import FEATURE_NAMES, FeatureDiscretizer, extract_continuous_features

CONFIGS = {"E1": {"threshold": 128, "q": 2}, "E2": {"threshold": 128, "q": 3}, "E3": {"threshold": 128, "q": 4}, "E4": {"threshold": 64, "q": 3}, "E5": {"threshold": 96, "q": 3}}

def make_folds(y):
    rng = np.random.default_rng(2024591037); parts = [[] for _ in range(3)]
    for c in range(10):
        ix = np.flatnonzero(y == c); rng.shuffle(ix)
        for k, part in enumerate(np.array_split(ix, 3)): parts[k].extend(part.tolist())
    return [np.array(sorted(part)) for part in parts]

def make_config(values, q):
    cfg = {}
    for j, name in enumerate(FEATURE_NAMES[:9]):
        cfg[name] = {"kind": "continuous", "cutpoints": np.quantile(values[:, j], np.linspace(0, 1, q + 1)[1:-1]).tolist(), "n_states": q}
    cfg["hole_count"] = {"kind": "categorical", "n_states": 3, "states": ["0", "1", "2_or_more"]}
    return cfg

def evaluate(y, pred, proba):
    cm = np.zeros((10, 10), dtype=int)
    for truth, guess in zip(y, pred): cm[truth, guess] += 1
    f1 = []
    for c in range(10):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
        f1.append(2 * p * r / (p + r) if p + r else 0)
    return float(np.mean(pred == y)), float(np.mean(f1)), float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-300, 1))))

def collision_stats(features, y):
    groups = {}
    for i, key in enumerate(map(tuple, features.tolist())): groups.setdefault(key, []).append(i)
    multi = [ix for ix in groups.values() if len(set(y[ix])) > 1]
    majority = sum(max(np.bincount(y[ix], minlength=10)) for ix in groups.values())
    return len(groups), len(multi), sum(map(len, multi)) / len(y), majority / len(y)

def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    (OUT / "experiment_configs.json").write_text(json.dumps(CONFIGS, indent=2), encoding="utf-8")
    indices = np.load(DATA / "splits/train_indices.npy")
    images = _read_idx(DATA / "train-images-idx3-ubyte.gz")[indices]
    labels = _read_idx(DATA / "train-labels-idx1-ubyte.gz").astype(int)[indices]
    folds = make_folds(labels); continuous = {t: extract_continuous_features(images, threshold=t) for t in (64, 96, 128)}
    metric_rows = []; fold_rows = []; collision_rows = []; coverage_rows = []; cpt_rows = []; threshold_rows = []
    for experiment, spec in CONFIGS.items():
        q, threshold = spec["q"], spec["threshold"]; pred = np.full(len(labels), -1); proba = np.zeros((len(labels), 10))
        for fold, val in enumerate(folds):
            train = np.setdiff1d(np.arange(len(labels)), val); values = continuous[threshold]; config = make_config(values[train], q)
            train_x = FeatureDiscretizer(config).transform(values[train]); val_x = FeatureDiscretizer(config).transform(values[val])
            model = BayesNetClassifier(alpha=1.0, dag="D1", state_counts=[q] * 9 + [3]).fit_discrete(train_x, labels[train])
            pred[val] = model.predict(val_x); proba[val] = model.predict_proba(val_x)
            fold_rows.append([experiment, fold, *evaluate(labels[val], pred[val], proba[val])])
            unique, multi, fraction, majority = collision_stats(train_x, labels[train]); collision_rows.append([experiment, fold, unique, multi, fraction, majority])
            for j, name in enumerate(FEATURE_NAMES):
                counts = np.bincount(train_x[:, j], minlength=model.state_counts[j]); groups = model.parent_group_counts_[name]
                parent_count = len(groups.reshape(-1)); params = parent_count * (model.state_counts[j] - 1)
                coverage_rows.append([experiment, fold, name, model.state_counts[j], *counts.tolist(), *[x / len(train_x) for x in counts]])
                cpt_rows.append([experiment, fold, name, parent_count, params, int(np.count_nonzero(groups == 0)), int(groups.min()), int(np.quantile(groups, .1))])
        metric_rows.append([experiment, *evaluate(labels, pred, proba)])
    with (OUT / "metrics_oof.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "oof_accuracy", "oof_macro_f1", "oof_log_loss"]); w.writerows(metric_rows)
    with (OUT / "fold_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "fold", "accuracy", "macro_f1", "log_loss"]); w.writerows(fold_rows)
    with (OUT / "feature_collision_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "fold", "unique_vectors", "multi_class_vectors", "cross_class_sample_fraction", "majority_vote_accuracy"]); w.writerows(collision_rows)
    with (OUT / "state_coverage.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "fold", "feature", "n_states", "counts", "proportions"]); w.writerows(coverage_rows)
    with (OUT / "cpt_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "fold", "feature", "parent_configurations", "independent_parameters", "zero_parent_configs", "min_group_n", "p10_group_n"]); w.writerows(cpt_rows)
    base = continuous[128][:, 9].astype(int)
    for t in (64, 96, 128):
        current = continuous[t][:, 9].astype(int)
        for a in range(3):
            for b in range(3): threshold_rows.append([t, a, b, int(np.count_nonzero((base == a) & (current == b)))])
    with (OUT / "threshold_stability.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["threshold", "state_t128", "state_current", "count"]); w.writerows(threshold_rows)
    feature_shift = []
    for t in (64, 96):
        for j, name in enumerate(FEATURE_NAMES[:9]):
            diff = np.abs(continuous[t][:, j] - continuous[128][:, j])
            feature_shift.append([t, name, float(np.mean(diff)), float(np.median(diff)), float(np.quantile(diff, .95)), float(np.max(diff))])
    with (OUT / "threshold_feature_shift.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["threshold", "feature", "mean_abs_change", "median_abs_change", "q95_abs_change", "max_abs_change"]); w.writerows(feature_shift)
    x = np.arange(5); fig, ax = plt.subplots(figsize=(8, 5)); ax.bar(x - .2, [r[1] for r in metric_rows], .4, label="Accuracy"); ax.bar(x + .2, [r[2] for r in metric_rows], .4, label="Macro F1"); ax.set_xticks(x, list(CONFIGS)); ax.set_ylim(0, 1); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "metrics_comparison.png", dpi=150); plt.close(fig)
    report = {"status": "completed", "configs": CONFIGS, "protocol": {"train_samples": 54000, "folds": 3, "seed": 2024591037, "validation_used": False, "official_test_used": False, "thresholds_fit_per_fold": True}, "metrics": {r[0]: {"accuracy": r[1], "macro_f1": r[2], "log_loss": r[3]} for r in metric_rows}, "outputs": ["metrics_oof.csv", "feature_collision_summary.csv", "state_coverage.csv", "cpt_diagnostics.csv", "threshold_stability.csv", "threshold_feature_shift.csv"], "checks": {"same_folds": True, "hole_states": ["0", "1", "2+"], "dag": "D1"}}
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text("# Sensitivity V0.1\n\n固定 E1-E5、三折 OOF 和 D1 星形结构；未使用验证集或测试集。运行：`python experiments\\bayes_net\\tools\\run_sensitivity_v0_1.py`。", encoding="utf-8")

if __name__ == "__main__": main()
