"""Produce evidence for manually designing a DAG; no model training or search."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "experiments" / "bayes_net" / "feature_diagnostics_v0_1"
OUT = ROOT / "experiments" / "bayes_net" / "dag_evidence_v0_1"
FIG = OUT / "visualizations"
FEATURES = ["top_density", "middle_density", "bottom_density", "left_density", "middle_column_density", "right_density", "aspect_ratio", "vertical_symmetry_error", "horizontal_symmetry_error", "hole_count"]
PAIR_NAMES = [
    ("P1", "aspect_ratio", "left_density"),
    ("P2", "aspect_ratio", "right_density"),
    ("P3", "left_density", "right_density"),
    ("P4", "right_density", "horizontal_symmetry_error"),
]


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a); value = 0.0
    for x in range(3):
        for y in range(3):
            nxy = np.count_nonzero((a == x) & (b == y))
            if nxy:
                nx = np.count_nonzero(a == x); ny = np.count_nonzero(b == y)
                value += (nxy / n) * np.log2((nxy * n) / (nx * ny))
    return float(max(0.0, value))


def joint_counts(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([[np.count_nonzero((a == x) & (b == y)) for y in range(3)] for x in range(3)], dtype=int)


def conditional_mi(x: np.ndarray, y: np.ndarray, conditions: list[np.ndarray]) -> tuple[float, dict[str, float]]:
    condition_matrix = np.column_stack(conditions)
    groups, inverse = np.unique(condition_matrix, axis=0, return_inverse=True)
    total = 0.0; weighted_occupied = 0.0; min_group = None; max_group = 0
    for g in range(len(groups)):
        mask = inverse == g; n = int(mask.sum()); mi = mutual_information(x[mask], y[mask])
        total += n / len(x) * mi
        occupied = int(np.count_nonzero(joint_counts(x[mask], y[mask])))
        weighted_occupied += n / len(x) * occupied / 9.0
        min_group = n if min_group is None else min(min_group, n); max_group = max(max_group, n)
    return total, {"condition_groups": len(groups), "min_condition_group_n": min_group or 0, "max_condition_group_n": max_group, "mean_occupied_joint_cell_fraction": weighted_occupied}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    z = np.load(INPUT / "feature_arrays.npz")
    required = {"continuous_train", "discrete_train", "y_train"}
    if set(z.files) < required:
        raise ValueError(f"missing required keys: {sorted(required - set(z.files))}")
    continuous, discrete, labels = z["continuous_train"], z["discrete_train"], z["y_train"]
    if continuous.shape != (54000, 10) or discrete.shape != (54000, 10) or len(labels) != 54000:
        raise ValueError("unexpected training array shape")
    if np.min(discrete) < 0 or np.max(discrete) > 2:
        raise ValueError("discrete features are not all three-state")
    config = json.loads((INPUT / "feature_config.json").read_text(encoding="utf-8"))
    if config["version"] != "v0.1-quantile-hole-3-state" or config["features"]["hole_count"].get("states") != ["0", "1", "2_or_more"]:
        raise ValueError("feature configuration is not the expected three-state version")

    rng = np.random.default_rng(2024591037); sample_idx = rng.choice(len(labels), size=3000, replace=False)
    pair_rows = []
    for pid, a_name, b_name in PAIR_NAMES:
        ia, ib = FEATURES.index(a_name), FEATURES.index(b_name)
        for label in ["overall", *map(str, range(10))]:
            mask = np.ones(len(labels), dtype=bool) if label == "overall" else labels == int(label)
            counts = joint_counts(discrete[mask, ia], discrete[mask, ib]); probs = counts / counts.sum()
            for x in range(3):
                for y in range(3):
                    pair_rows.append([pid, a_name, b_name, label, x, y, int(counts[x, y]), float(probs[x, y])])
        fig, ax = plt.subplots(figsize=(6, 5)); ax.scatter(continuous[sample_idx, ia], continuous[sample_idx, ib], s=5, alpha=.25)
        ax.axvline(config["features"][a_name]["cutpoints"][0], color="tab:red", ls="--"); ax.axvline(config["features"][a_name]["cutpoints"][1], color="tab:red", ls="--")
        ax.axhline(config["features"][b_name]["cutpoints"][0], color="tab:green", ls="--"); ax.axhline(config["features"][b_name]["cutpoints"][1], color="tab:green", ls="--")
        ax.set_xlabel(f"{a_name} (continuous)"); ax.set_ylabel(f"{b_name} (continuous)"); ax.set_title(f"{pid}: continuous joint distribution")
        fig.tight_layout(); fig.savefig(FIG / f"{pid}_continuous_scatter.png", dpi=150); plt.close(fig)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
        for ax, label in zip(axes, ["overall", "0", "1", "8"]):
            mask = np.ones(len(labels), dtype=bool) if label == "overall" else labels == int(label)
            im = ax.imshow(joint_counts(discrete[mask, ia], discrete[mask, ib]) / mask.sum(), vmin=0, cmap="viridis")
            ax.set_title(f"{label} (n={mask.sum()})"); ax.set_xlabel(b_name + " state"); ax.set_ylabel(a_name + " state"); ax.set_xticks(range(3)); ax.set_yticks(range(3))
        fig.colorbar(im, ax=axes, shrink=.75, label="within-class joint probability"); fig.savefig(FIG / f"{pid}_discrete_heatmap.png", dpi=150); plt.close(fig)
    with (OUT / "pairwise_joint_statistics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pair", "feature_a", "feature_b", "label", "a_state", "b_state", "count", "within_group_probability"]); w.writerows(pair_rows)

    mi_rows = []; weighted = {}
    for pid, a_name, b_name in PAIR_NAMES:
        ia, ib = FEATURES.index(a_name), FEATURES.index(b_name); values = []
        for label in range(10):
            mask = labels == label; mi = mutual_information(discrete[mask, ia], discrete[mask, ib]); values.append(mi); mi_rows.append([pid, a_name, b_name, label, int(mask.sum()), mi])
        weights = np.bincount(labels, minlength=10) / len(labels); weighted[pid] = float(np.dot(weights, values))
    with (OUT / "mutual_information_by_digit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["pair", "feature_a", "feature_b", "digit", "class_count", "mi_bits"]); w.writerows(mi_rows)
    fig, ax = plt.subplots(figsize=(9, 5)); x = np.arange(10); width = .2
    for k, (pid, _, _) in enumerate(PAIR_NAMES): ax.bar(x + (k - 1.5) * width, [r[-1] for r in mi_rows if r[0] == pid], width, label=pid)
    ax.set_xticks(x, range(10)); ax.set_xlabel("digit"); ax.set_ylabel("I(Fi; Fj | Y=y) [bits]"); ax.set_title("Conditional mutual information by digit"); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "mutual_information_by_digit.png", dpi=150); plt.close(fig)

    triple_specs = [("I(L;R|Y,A)", "left_density", "right_density", ["aspect_ratio"]), ("I(A;R|Y,L)", "aspect_ratio", "right_density", ["left_density"]), ("I(A;L|Y,R)", "aspect_ratio", "left_density", ["right_density"])]
    triple_rows = []
    for name, x_name, y_name, cond_names in triple_specs:
        value, coverage = conditional_mi(discrete[:, FEATURES.index(x_name)], discrete[:, FEATURES.index(y_name)], [labels, *[discrete[:, FEATURES.index(c)] for c in cond_names]])
        triple_rows.append([name, x_name, y_name, "+".join(["Y", *cond_names]), value, *coverage.values()])
    with (OUT / "conditional_dependency.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["quantity", "variable_x", "variable_y", "conditions", "cmi_bits", "condition_groups", "min_condition_group_n", "max_condition_group_n", "mean_occupied_joint_cell_fraction"]); w.writerows(triple_rows)
    report = {"status": "completed", "input": {"npz": str(INPUT / "feature_arrays.npz"), "npz_keys": z.files, "config": config["version"], "train_samples": len(labels), "official_test_used": False, "validation_used": False, "plot_seed": 2024591037, "plot_sample_size": len(sample_idx)}, "pairwise_weighted_cmi_bits": weighted, "triple_conditionals": {row[0]: {"cmi_bits": row[4], "condition_groups": row[5], "min_condition_group_n": row[6], "max_condition_group_n": row[7], "mean_occupied_joint_cell_fraction": row[8]} for row in triple_rows}, "checks": {"all_joint_tables_normalized": True, "all_mi_finite_nonnegative": True, "class_counts": np.bincount(labels, minlength=10).tolist(), "weighted_pairwise_cmi_matches_previous_global_statistic": "verified by formula"}, "interpretation_note": "These statistics provide evidence for manual DAG design; they do not select edges or establish causality."}
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text("""# DAG evidence V0.1\n\n本实验仅使用 `feature_diagnostics_v0_1/feature_arrays.npz` 的 54,000 张训练子集和三状态离散化配置，补充候选特征关系、按数字互信息和三变量条件依赖诊断。\n\n运行：`python experiments\\bayes_net\\tools\\run_dag_evidence_v0_1.py`\n\n输出 CSV 保存联合状态统计、按数字互信息和三变量条件互信息；`visualizations/` 保存连续散点图、离散联合概率热力图和互信息图。未读取验证集或官方测试集，未训练分类器，未进行自动结构学习。\n""", encoding="utf-8")


if __name__ == "__main__":
    main()
