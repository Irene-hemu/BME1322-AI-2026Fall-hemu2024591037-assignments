from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
SRC = ROOT / "experiments" / "bayes_net" / "v0_2" / "feature_pool_diagnostics"
OUT = ROOT / "experiments" / "bayes_net" / "v0_3" / "diagnostics" / "ul_quantization_audit_v0_3_02"
COMMON = ROOT / "experiments" / "bayes_net" / "common"
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(COMMON))
from mnist_loader import _read_idx  # noqa: E402
from features_v0_3 import v02_compatible_bulge  # noqa: E402


NAMES = ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "Rh", "Rv", "U", "L"]
FULL = [
    "global_horizontal_gradient_share", "upper_horizontal_gradient_share", "lower_horizontal_gradient_share",
    "vertical_runs_middle", "horizontal_runs_top", "horizontal_runs_bottom", "hole_count",
    "largest_hole_bbox_ratio", "longest_horizontal_run", "longest_vertical_run",
    "upper_lateral_bulge", "lower_lateral_bulge",
]
EDGE_D6B = [("H", "A"), ("H", "L"), ("G", "Tu"), ("G", "Tl"), ("Tu", "U"), ("Hb", "Rv")]
SEED = 2024591037
PAIRS = ((2, 3), (2, 5), (3, 5))


def csvw(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def folds(y: np.ndarray) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    parts = [[] for _ in range(3)]
    for digit in range(10):
        indices = np.flatnonzero(y == digit)
        rng.shuffle(indices)
        for fold, part in enumerate(np.array_split(indices, 3)):
            parts[fold].extend(part.tolist())
    return [np.array(sorted(part)) for part in parts]


def quantile_cuts(x: np.ndarray, feature_index: int) -> np.ndarray:
    if feature_index == 6:
        return np.array([0.5, 1.5])
    return np.unique(np.quantile(x, [0.25, 0.5, 0.75]))


def direction_fit(x: np.ndarray) -> tuple[float, float]:
    negative = x[x < 0]
    positive = x[x > 0]
    neg_cut = float(np.median(negative)) if len(negative) else 0.0
    pos_cut = float(np.median(positive)) if len(positive) else 0.0
    return neg_cut, pos_cut


def direction_transform(x: np.ndarray, cuts: tuple[float, float]) -> np.ndarray:
    neg_cut, pos_cut = cuts
    out = np.ones(len(x), dtype=int)  # exact zero is fixed to state 1
    neg = x < 0
    pos = x > 0
    out[neg] = (x[neg] >= neg_cut).astype(int)
    out[pos] = 2 + (x[pos] > pos_cut).astype(int)
    return out


def disc_fit(x: np.ndarray, mode: str, feature_index: int) -> tuple[np.ndarray, object]:
    if mode == "direction" and feature_index in (10, 11):
        cuts = direction_fit(x)
        return direction_transform(x, cuts), cuts
    cuts = quantile_cuts(x, feature_index)
    return np.digitize(x, cuts), cuts


def apply_disc(x: np.ndarray, mode: str, feature_index: int, cuts: object) -> np.ndarray:
    if mode == "direction" and feature_index in (10, 11):
        return direction_transform(x, cuts)
    return np.digitize(x, np.asarray(cuts))


def make_folds(values: np.ndarray, y: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    fs = folds(y)
    oof = np.zeros_like(values, dtype=int)
    cut_rows = []
    for fold, valid in enumerate(fs):
        train = np.setdiff1d(np.arange(len(y)), valid)
        for j, name in enumerate(NAMES):
            _, cuts = disc_fit(values[train, j], mode, j)
            oof[valid, j] = apply_disc(values[valid, j], mode, j, cuts)
            if j in (10, 11):
                if mode == "direction":
                    cut_rows.append({"mode": mode, "fold": fold, "feature": name, "cut_1": float(cuts[0]), "cut_2": 0.0, "cut_3": float(cuts[1]), "zero_state": 1})
                else:
                    q = np.asarray(cuts, dtype=float)
                    cut_rows.append({"mode": mode, "fold": fold, "feature": name, "cut_1": float(q[0]), "cut_2": float(q[1]), "cut_3": float(q[2]), "zero_state": "n/a"})
    return oof, np.asarray(fs, dtype=object), cut_rows


def metric(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict:
    cm = np.zeros((10, 10), dtype=int)
    for actual, predicted in zip(y, pred):
        cm[actual, predicted] += 1
    f1 = []
    for c in range(10):
        tp = cm[c, c]
        precision = tp / (cm[:, c].sum() or 1)
        recall = tp / (cm[c].sum() or 1)
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"accuracy": float(np.mean(pred == y)), "macro_f1": float(np.mean(f1)), "log_loss": float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-300, 1))))}, cm


def predict_d6b(train_x: np.ndarray, train_y: np.ndarray, valid_x: np.ndarray, edges: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    parents = {name: [] for name in NAMES}
    for parent, child in edges:
        parents[child] = [parent]
    prior = (np.bincount(train_y, minlength=10) + 1) / (len(train_y) + 10)
    score = np.tile(np.log(prior), (len(valid_x), 1))
    support = []
    for j, name in enumerate(NAMES):
        parent = parents[name]
        parent_index = NAMES.index(parent[0]) if parent else None
        child_states = int(max(train_x[:, j].max(), valid_x[:, j].max()) + 1)
        parent_states = int(max(train_x[:, parent_index].max(), valid_x[:, parent_index].max()) + 1) if parent else 1
        counts = np.ones((10, parent_states, child_states))
        for c in range(10):
            for p in range(parent_states):
                mask = (train_y == c) & ((train_x[:, parent_index] == p) if parent else True)
                counts[c, p] += np.bincount(train_x[mask, j], minlength=child_states)
        probs = counts / counts.sum(2, keepdims=True)
        for p in range(parent_states):
            support.append({"feature": name, "parent": parent[0] if parent else "Y_only", "parent_state": p, "child_states": child_states, "parent_states": parent_states, "condition_total": int(counts[:, p, :].sum() - 10 * child_states), "class_parent_support": json.dumps([int(v) for v in (counts[:, p, :].sum(1) - child_states).tolist()])})
        for c in range(10):
            score[:, c] += np.log(probs[c, valid_x[:, parent_index] if parent else 0, valid_x[:, j]])
    normalized = score - score.max(1, keepdims=True)
    proba = np.exp(normalized)
    proba /= proba.sum(1, keepdims=True)
    return np.argmax(score, axis=1), proba, support


def collision_rows(states: np.ndarray, y: np.ndarray, tag: str) -> list[dict]:
    rows = []
    for left, right in PAIRS:
        mask = np.isin(y, (left, right))
        groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for index in np.flatnonzero(mask):
            groups[tuple(states[index].tolist())].append(int(index))
        shared = [members for members in groups.values() if {int(y[i]) for i in members} == {left, right}]
        shared_count = sum(len(members) for members in shared)
        denominator = int(np.sum(y == left) + np.sum(y == right))
        rows.append({"mode": tag, "pair": f"{left}vs{right}", "shared_vectors": len(shared), "shared_sample_count": shared_count, "shared_sample_fraction": shared_count / denominator, "denominator": denominator})
    return rows


def conditional_state_rows(states: np.ndarray, continuous: np.ndarray, y: np.ndarray, mode: str) -> list[dict]:
    rows = []
    mask = np.isin(y, (2, 3, 5))
    for j, name in enumerate(("U", "L"), start=10):
        for state in sorted(np.unique(states[mask, j])):
            indices = np.flatnonzero(mask & (states[:, j] == state))
            row = {"mode": mode, "feature": name, "state": int(state), "n": len(indices)}
            for digit in (2, 3, 5):
                x = continuous[indices[y[indices] == digit], j]
                row[f"n_{digit}"] = len(x)
                row[f"mean_{digit}"] = float(np.mean(x)) if len(x) else ""
                row[f"median_{digit}"] = float(np.median(x)) if len(x) else ""
            rows.append(row)
    return rows


def make_plot(cut_rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, feature in zip(axes, ("U", "L")):
        for mode, color in (("quantile", "#1f77b4"), ("direction", "#d62728")):
            rows = [r for r in cut_rows if r["mode"] == mode and r["feature"] == feature]
            x = [r["fold"] for r in rows]
            for key, style, label in (("cut_1", "--", "cut 1"), ("cut_2", ":", "cut 2"), ("cut_3", "-.", "cut 3")):
                vals = [r[key] for r in rows]
                if any(isinstance(v, float) and np.isfinite(v) for v in vals):
                    ax.plot(x, vals, marker="o", linestyle=style, color=color, alpha=0.8, label=f"{mode} {label}")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{feature} fold-fitted cutpoints")
        ax.set_xlabel("validation fold")
        ax.set_ylabel("raw value")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fold_cutpoints.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SRC / "feature_matrix.npz", allow_pickle=True)
    base = z["values"]
    y = z["labels"].astype(int)
    images = _read_idx(DATA / "train-images-idx3-ubyte.gz")[z["sample_index"]]
    feature_names = [str(value) for value in z["feature_names"]]
    base_indices = [feature_names.index(name) for name in FULL[:10]]
    values = np.c_[base[:, base_indices], v02_compatible_bulge(images)]
    assert len(values) == 54000 and np.array_equal(y, z["labels"].astype(int))

    q_states, fold_indices, q_cuts = make_folds(values, y, "quantile")
    d_states, _, d_cuts = make_folds(values, y, "direction")
    csvw(OUT / "ul_cutpoints.csv", q_cuts + d_cuts)
    csvw(OUT / "ul_state_composition.csv", conditional_state_rows(q_states, values, y, "quantile") + conditional_state_rows(d_states, values, y, "direction"))
    csvw(OUT / "collision_summary.csv", collision_rows(q_states, y, "quantile") + collision_rows(d_states, y, "direction"))
    make_plot(q_cuts + d_cuts)

    metrics = []
    confusion_rows = []
    cpt_rows = []
    for mode, states in (("quantile", q_states), ("direction", d_states)):
        pred = np.zeros(len(y), dtype=int)
        proba = np.zeros((len(y), 10))
        for fold, valid in enumerate(fold_indices):
            train = np.setdiff1d(np.arange(len(y)), valid)
            p, pp, support = predict_d6b(states[train], y[train], states[valid], EDGE_D6B)
            pred[valid], proba[valid] = p, pp
            cpt_rows.extend({"mode": mode, "fold": fold, **row} for row in support)
        result, cm = metric(y, pred, proba)
        metrics.append({"mode": mode, **result})
        for actual, predicted in ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2)):
            confusion_rows.append({"mode": mode, "actual": actual, "predicted": predicted, "count": int(cm[actual, predicted])})
    csvw(OUT / "oof_metrics.csv", metrics)
    csvw(OUT / "selected_confusions.csv", confusion_rows)
    csvw(OUT / "cpt_support.csv", cpt_rows)

    config = {
        "status": "completed",
        "source": "V0.2 feature_pool_diagnostics/feature_matrix.npz plus official training images",
        "samples": 54000,
        "digits_for_collision_audit": [2, 3, 5],
        "threshold": 64,
        "folds": 3,
        "seed": SEED,
        "dag": "D6b",
        "alpha": 1.0,
        "official_test_used": False,
        "feature_formula_changed": False,
        "direction_zero_state": 1,
        "outputs": ["ul_cutpoints.csv", "ul_state_composition.csv", "collision_summary.csv", "oof_metrics.csv", "selected_confusions.csv", "cpt_support.csv", "fold_cutpoints.png"],
    }
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
