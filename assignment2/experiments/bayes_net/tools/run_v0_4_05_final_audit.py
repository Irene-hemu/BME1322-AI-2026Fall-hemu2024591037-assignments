"""V0.4-05: final model audit, DAG figure and report figures.

Refits the frozen model on the full 60,000 training images to record the
actual cut points, state counts and CPT support.  Also writes the DAG diagram,
a feature-illustration figure and the model-comparison figures used by
``report.md``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "assignment2-data" / "assignment2-data" / "mnist")]
from mnist_loader import load_mnist  # noqa: E402
from bayes_net import BayesNetClassifier, DAG_EDGES, FEATURE_NAMES  # noqa: E402

OUT = ROOT / "experiments" / "bayes_net" / "v0_4" / "04_final_model"
FIG = ROOT / "figures"
V04_FIG = ROOT / "experiments" / "bayes_net" / "v0_4" / "visualizations"
SHORT = {
    "upper_horizontal_gradient_share": "Tu",
    "lower_horizontal_gradient_share": "Tl",
    "vertical_runs_middle": "V",
    "horizontal_runs_top": "Ht",
    "horizontal_runs_bottom": "Hb",
    "hole_count": "H",
    "largest_hole_bbox_ratio": "A",
    "upper_left_bulge": "UL",
    "upper_right_bulge": "UR",
    "lower_left_bulge": "LL",
    "lower_right_bulge": "LR",
    "waist_ratio": "WR",
}


def csvw(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_dag(path: Path) -> None:
    positions = {
        "upper_horizontal_gradient_share": (0.10, 0.72),
        "vertical_runs_middle": (0.36, 0.72),
        "lower_horizontal_gradient_share": (0.62, 0.72),
        "upper_left_bulge": (0.88, 0.72),
        "horizontal_runs_top": (0.22, 0.45),
        "hole_count": (0.44, 0.45),
        "lower_left_bulge": (0.66, 0.45),
        "waist_ratio": (0.88, 0.45),
        "horizontal_runs_bottom": (0.22, 0.18),
        "largest_hole_bbox_ratio": (0.44, 0.18),
        "upper_right_bulge": (0.66, 0.18),
        "lower_right_bulge": (0.88, 0.18),
    }
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.02, 1.08)
    ax.axis("off")
    ax.text(0.5, 1.01, "Y (digit class)", ha="center", va="center", fontsize=12, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#f2c14e", edgecolor="black"))
    for name, (x, y) in positions.items():
        ax.text(x, y, SHORT[name], ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.38", facecolor="#dce9f7", edgecolor="#2c5f8a"))
        # Y -> feature
        ax.add_patch(FancyArrowPatch((0.5, 0.955), (x, y + 0.045), arrowstyle="-|>",
                                     mutation_scale=8, color="#9aa7b4", linewidth=0.8, alpha=0.65))
    for parent, child in DAG_EDGES:
        x1, y1 = positions[parent]
        x2, y2 = positions[child]
        ax.add_patch(FancyArrowPatch((x1, y1 - 0.045), (x2, y2 + 0.045), arrowstyle="-|>",
                                     mutation_scale=13, color="#b23a48", linewidth=1.8))
    ax.text(0.5, 0.03,
            "Red arrows: six feature-to-feature edges.  Grey arrows: Y -> every feature (omitted labels for clarity).",
            ha="center", fontsize=9, color="#333333")
    ax.set_title("V0.4 hand-specified Bayesian network (D6-waist)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_feature_illustration(images: np.ndarray, labels: np.ndarray, path: Path) -> None:
    rng = np.random.default_rng(2024591037)
    chosen = []
    for digit in (2, 3, 5):
        indices = np.flatnonzero(labels == digit)
        chosen.append(indices[rng.integers(0, len(indices))])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, index in zip(axes, chosen):
        image = images[index].astype(float)
        binary = image >= 64
        rows, cols = np.where(binary)
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=255)
        h = r1 - r0 + 1
        # Six bands used by the split bulges.
        for k in range(1, 6):
            y = r0 + h * k / 6.0 - 0.5
            ax.axhline(y, color="#1f77b4", linewidth=0.7, alpha=0.7)
        # Top / middle / bottom span bands.
        for start, stop, color in ((0, 1 / 6, "#2ca02c"), (5 / 12, 7 / 12, "#9467bd"), (5 / 6, 1, "#ff7f0e")):
            y0 = r0 + h * start - 0.5
            y1 = r0 + h * stop - 0.5
            ax.axhspan(y0, y1, color=color, alpha=0.18)
        # Median boundaries per band.
        valid = np.flatnonzero(binary[r0:r1 + 1].any(axis=1)) + r0
        groups = np.array_split(valid, 6)
        for group in groups:
            lefts = [np.flatnonzero(binary[row])[0] for row in group]
            rights = [np.flatnonzero(binary[row])[-1] for row in group]
            y = float(np.mean(group))
            ax.plot([np.median(lefts), np.median(rights)], [y, y], color="#d62728", linewidth=1.4)
        ax.set_title(f"digit {int(labels[index])}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Feature geometry: six valid-row bands (blue), top/middle/bottom span bands (green/purple/orange), "
                 "median left/right boundaries (red)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_comparison(path: Path) -> None:
    rows = list(csv.DictReader((OUT / "test_metrics.csv").open(encoding="utf-8")))
    models = [row["model"] for row in rows]
    accuracy = [float(row["accuracy"]) for row in rows]
    macro_f1 = [float(row["macro_f1"]) for row in rows]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.35
    bars1 = ax.bar(x - width / 2, accuracy, width, label="Accuracy", color="#2c7fb8")
    bars2 = ax.bar(x + width / 2, macro_f1, width, label="Macro F1", color="#f0a04b")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                    f"{bar.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" Bayesian network", " BN") for m in models])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("test score")
    ax.set_title("Official test performance: V0.4 BN vs pixel Naive Bayes")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_error_comparison(path: Path) -> None:
    baseline = {(2, 3): 177, (3, 2): 169, (3, 5): 98, (5, 3): 114, (2, 5): 69, (5, 2): 75}
    pairs = list(baseline)
    v04 = {}
    for row in csv.DictReader((OUT / "test_error_pairs.csv").open(encoding="utf-8")):
        if row["model"] == "BN":
            v04[(int(row["actual"]), int(row["predicted"]))] = int(row["count"])
    x = np.arange(len(pairs))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    old = [baseline[pair] for pair in pairs]
    new = [v04.get(pair, 0) for pair in pairs]
    ax.bar(x - width / 2, old, width, label="V0.2 D6b (baseline)", color="#b0b0b0")
    ax.bar(x + width / 2, new, width, label="V0.4 D6-waist", color="#b23a48")
    for i, (a, b) in enumerate(zip(old, new)):
        ax.text(i - width / 2, a + 2, str(a), ha="center", fontsize=7)
        ax.text(i + width / 2, b + 2, str(b), ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}→{b}" for a, b in pairs])
    ax.set_ylabel("test errors")
    ax.set_title("Directed 2/3/5 errors on the official test set")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    V04_FIG.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_test, y_test = load_mnist(str(ROOT / "assignment2-data" / "assignment2-data" / "mnist"))
    model = BayesNetClassifier(alpha=1.0).fit(X_train, y_train)
    discretizer = model.discretizer_
    states = model._model._encode(X_train)

    state_rows = []
    for j, name in enumerate(FEATURE_NAMES):
        counts = np.bincount(states[:, j], minlength=discretizer.state_counts_[j])
        state_rows.append({
            "feature": name, "short": SHORT[name], "state_count": discretizer.state_counts_[j],
            "cutpoints": json.dumps(discretizer.cutpoints_[j].tolist()),
            "state_counts": json.dumps([int(v) for v in counts]),
            "zero_fraction": float(np.mean(states[:, j] == 0)),
        })
    csvw(OUT / "final_feature_states.csv", state_rows)

    support_rows = []
    for j, name in enumerate(FEATURE_NAMES):
        parent_index = model._model.parents_[j][0] if model._model.parents_[j] else None
        parent_states = sorted(np.unique(states[:, parent_index])) if parent_index is not None else [0]
        child_k = discretizer.state_counts_[j]
        for p in parent_states:
            mask_parent = states[:, parent_index] == p if parent_index is not None else np.ones(len(y_train), dtype=bool)
            class_counts = []
            zero_cells = 0
            for c in range(10):
                counts = np.bincount(states[mask_parent & (y_train == c), j], minlength=child_k)
                class_counts.append([int(v) for v in counts])
                zero_cells += int(np.sum(counts == 0))
            per_class = [sum(row) for row in class_counts]
            support_rows.append({
                "feature": name, "short": SHORT[name],
                "parent": "Y" if parent_index is None else FEATURE_NAMES[parent_index],
                "parent_state": int(p), "child_states": child_k,
                "condition_total": int(mask_parent.sum()),
                "zero_support_classes": int(sum(v == 0 for v in per_class)),
                "low_support_classes_lt5": int(sum(0 < v < 5 for v in per_class)),
                "zero_child_cells": zero_cells,
                "class_counts": json.dumps(class_counts),
            })
    csvw(OUT / "final_cpt_support.csv", support_rows)
    sparsity = {
        "records": len(support_rows),
        "conditions": len({(row["feature"], row["parent"], row["parent_state"]) for row in support_rows}),
        "zero_support_classes": int(sum(row["zero_support_classes"] for row in support_rows)),
        "low_support_classes_lt5": int(sum(row["low_support_classes_lt5"] for row in support_rows)),
        "zero_child_cells": int(sum(row["zero_child_cells"] for row in support_rows)),
        "total_child_cells": int(sum(row["child_states"] * 10 for row in support_rows)),
    }

    audit = {
        "status": "completed",
        "model": "V0.4 D6-waist",
        "features": list(FEATURE_NAMES),
        "dag_edges": [list(edge) for edge in DAG_EDGES],
        "alpha": 1.0,
        "max_states": 5,
        "training_samples": int(len(y_train)),
        "state_table": state_rows,
        "cpt_sparsity": sparsity,
        "notes": [
            "Cut points and state counts are from the final 60k fit.",
            "Zero support counts are pre-smoothing; Laplace alpha=1.0 makes all probabilities non-zero.",
            "The feature and DAG selection used training-internal OOF diagnostics only; the official test set was read once after freezing.",
        ],
    }
    (OUT / "final_model_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    draw_dag(FIG / "bayes_net_dag.png")
    draw_dag(V04_FIG / "bayes_net_dag.png")
    draw_feature_illustration(X_train, y_train, FIG / "feature_illustration.png")
    draw_comparison(FIG / "model_comparison.png")
    draw_error_comparison(FIG / "error_pair_comparison_235.png")
    for name in ("test_confusion_bn.png", "test_confusion_nb.png", "test_errors_bn.png"):
        source = OUT / "figures" / name
        if source.exists():
            target = FIG / name
            target.write_bytes(source.read_bytes())
    print(json.dumps({"audit_sparsity": sparsity, "figures": [str(p) for p in sorted(FIG.glob("*.png"))]},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
