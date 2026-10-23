"""V0.4-01: reproduce the frozen V0.2/V0.3 baseline and diagnose 2/3/5 errors.

No official test data is read.  The baseline is D6b + FI-MDL on the frozen
H04 representation, evaluated with the frozen 3-fold OOF split.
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

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import v0_4_core as core  # noqa: E402

COMMON = core.COMMON
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))
from features_v0_3 import v02_compatible_bulge  # noqa: E402
from features_v0_4 import BULGE_NAMES, extract_v04_features  # noqa: E402

OUT = core.V04 / "01_error_analysis"
FIG = OUT / "figures"
H04_NAMES = ["G", "Tu", "Tl", "V", "Ht", "Hb", "H", "A", "Rh", "Rv", "U", "L"]
H04_FULL = [
    "global_horizontal_gradient_share", "upper_horizontal_gradient_share", "lower_horizontal_gradient_share",
    "vertical_runs_middle", "horizontal_runs_top", "horizontal_runs_bottom", "hole_count",
    "largest_hole_bbox_ratio", "longest_horizontal_run", "longest_vertical_run",
    "upper_lateral_bulge", "lower_lateral_bulge",
]
EDGE_D6B = [(6, 7), (6, 11), (0, 1), (0, 2), (1, 10), (5, 9)]
PAIRS = ((2, 3), (3, 2), (3, 5), (5, 3), (2, 5), (5, 2))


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


def build_values(base: np.ndarray, names: list[str], images: np.ndarray) -> tuple[np.ndarray, list[str]]:
    columns = [names.index(name) for name in H04_FULL[:10]]
    h04 = np.c_[base[:, columns], v02_compatible_bulge(images)]
    new = extract_v04_features(images)
    return np.c_[h04, new], H04_FULL + list(BULGE_NAMES)


def run_baseline(values: np.ndarray, y: np.ndarray, mode: str = "mdl", max_states: int = 4):
    values = values[:, :len(H04_NAMES)]
    folds = core.folds(y)
    pred = np.zeros(len(y), dtype=int)
    proba = np.zeros((len(y), 10))
    state_rows: list[dict] = []
    support_rows: list[dict] = []
    for fold, valid in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), valid)
        if mode == "mdl":
            tr_states, cuts, logs = core.fit_mdl(values[train], y[train], categorical={6}, max_states=max_states)
            va_states = core.apply_mdl(values[valid], cuts, categorical={6})
        else:
            tr_states, cuts = core.fit_quantile(values[train], q=max_states, categorical={6})
            va_states = core.apply_quantile(values[valid], cuts, categorical={6})
        n_states = [int(max(tr_states[:, j].max(), va_states[:, j].max()) + 1) for j in range(tr_states.shape[1])]
        p, pp, support = core.fit_predict_bn(tr_states, y[train], va_states, core.edge_dict(EDGE_D6B), n_states)
        pred[valid] = p
        proba[valid] = pp
        for row in logs:
            row = dict(row)
            row["fold"] = fold
            row["feature"] = H04_NAMES[row["feature_index"]]
            state_rows.append(row)
        for row in support:
            row = dict(row)
            row["fold"] = fold
            row["feature"] = H04_NAMES[row["feature_index"]]
            support_rows.append(row)
    result, cm = core.metrics(y, pred, proba)
    return pred, proba, result, cm, state_rows, support_rows


def profile(images: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalised row-wise left boundary, right boundary and span profiles."""
    left = np.zeros((len(images), 28))
    right = np.zeros((len(images), 28))
    span = np.zeros((len(images), 28))
    for i, image in enumerate(images):
        binary = image >= 64
        rows, cols = np.where(binary)
        if len(rows) == 0:
            continue
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        width = max(1, c1 - c0 + 1)
        height = max(1, r1 - r0 + 1)
        for t, fraction in enumerate(np.linspace(0, 1, 28)):
            row = r0 + int(round(fraction * (height - 1)))
            columns = np.flatnonzero(binary[row])
            if len(columns) == 0:
                left[i, t] = np.nan
                right[i, t] = np.nan
                span[i, t] = 0.0
            else:
                left[i, t] = (columns[0] - c0) / width
                right[i, t] = (columns[-1] - c0) / width
                span[i, t] = (columns[-1] - columns[0] + 1) / width
    return left, right, span


def plot_profiles(images: np.ndarray, y: np.ndarray, pred: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    x = np.linspace(0, 1, 28)
    for ax, digit in zip(axes[0], (2, 3, 5)):
        mask = y == digit
        left, right, span = profile(images[mask])
        ax.fill_between(x, np.nanmedian(left, 0), np.nanmedian(right, 0), color="#4c72b0", alpha=0.25)
        ax.plot(x, np.nanmedian(left, 0), color="#1f4e79", label="left boundary")
        ax.plot(x, np.nanmedian(right, 0), color="#c44e52", label="right boundary")
        ax.plot(x, np.nanmedian(span, 0), color="black", linestyle="--", label="span")
        ax.set_title(f"digit {digit}: correct/all")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.2)
    for ax, digit in zip(axes[1], (2, 3, 5)):
        wrong = (y == digit) & (pred != digit)
        correct = (y == digit) & (pred == digit)
        left_w, right_w, _ = profile(images[wrong])
        left_c, right_c, _ = profile(images[correct])
        ax.plot(x, np.nanmedian(left_c, 0), color="#1f4e79", label="correct left")
        ax.plot(x, np.nanmedian(right_c, 0), color="#c44e52", label="correct right")
        ax.plot(x, np.nanmedian(left_w, 0), color="#1f4e79", linestyle="--", label="error left")
        ax.plot(x, np.nanmedian(right_w, 0), color="#c44e52", linestyle="--", label="error right")
        ax.set_title(f"digit {digit}: errors (n={int(wrong.sum())})")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("normalised row position inside bbox")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_gallery(images: np.ndarray, y: np.ndarray, pred: np.ndarray, proba: np.ndarray, path: Path,
                 per_pair: int = 8) -> None:
    fig, axes = plt.subplots(len(PAIRS), per_pair, figsize=(1.5 * per_pair, 1.65 * len(PAIRS)))
    for row, (actual, predicted) in enumerate(PAIRS):
        mask = (y == actual) & (pred == predicted)
        indices = np.flatnonzero(mask)
        if len(indices):
            confidence = proba[indices, predicted]
            indices = indices[np.argsort(-confidence)]
        indices = indices[:per_pair]
        for col in range(per_pair):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(indices):
                index = indices[col]
                ax.imshow(images[index], cmap="gray_r", vmin=0, vmax=255)
                ax.set_title(f"{actual}→{predicted}\np={proba[index, predicted]:.2f}", fontsize=6)
            else:
                ax.axis("off")
        axes[row, 0].set_ylabel(f"{actual}→{predicted}", fontsize=8)
    fig.suptitle("Highest-confidence OOF errors for the frozen H04 + D6b + FI-MDL baseline", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_reference(images: np.ndarray, y: np.ndarray, path: Path, per_class: int = 8) -> None:
    fig, axes = plt.subplots(3, per_class, figsize=(1.5 * per_class, 4.2))
    rng = np.random.default_rng(core.SEED)
    for row, digit in enumerate((2, 3, 5)):
        indices = np.flatnonzero(y == digit)
        chosen = rng.choice(indices, size=min(per_class, len(indices)), replace=False)
        for col, index in enumerate(chosen):
            ax = axes[row, col]
            ax.imshow(images[index], cmap="gray_r", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(f"digit {digit}", fontsize=9)
    fig.suptitle("Reference training images for digits 2, 3 and 5", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    base, names, images, y, _ = core.load_base()
    values, feature_names = build_values(base, names, images)
    np.savez_compressed(OUT / "feature_matrix_v0_4.npz", values=values, labels=y,
                        feature_names=np.array(feature_names))
    print("feature matrix", values.shape, flush=True)

    pred, proba, result, cm, state_rows, support_rows = run_baseline(values, y)
    print("baseline", result, flush=True)

    csvw(OUT / "oof_metrics.csv", [result])
    np.savetxt(OUT / "oof_confusion.csv", cm, delimiter=",", fmt="%d")
    np.savez_compressed(OUT / "oof_predictions.npz", pred=pred, proba=proba, y=y)
    csvw(OUT / "mdl_state_statistics.csv", state_rows)
    csvw(OUT / "cpt_support.csv", support_rows)

    # Error counts and feature comparison.
    rows = []
    for actual, predicted in PAIRS:
        mask = (y == actual) & (pred == predicted)
        rows.append({"actual": actual, "predicted": predicted, "count": int(mask.sum()),
                     "fraction_of_actual": float(mask.sum() / np.sum(y == actual))})
    csvw(OUT / "selected_confusions.csv", rows)

    comparison = []
    for digit in (2, 3, 5):
        for status, mask in (("correct", (y == digit) & (pred == digit)), ("error", (y == digit) & (pred != digit))):
            for j, name in enumerate(feature_names):
                values_j = values[mask, j]
                comparison.append({
                    "digit": digit, "status": status, "n": int(mask.sum()), "feature": name,
                    "mean": float(np.mean(values_j)), "median": float(np.median(values_j)),
                    "std": float(np.std(values_j)), "zero_fraction": float(np.mean(values_j == 0)),
                })
    csvw(OUT / "feature_comparison_errors_vs_correct.csv", comparison)

    plot_gallery(images, y, pred, proba, FIG / "error_gallery_235.png")
    plot_reference(images, y, FIG / "reference_235.png")
    plot_profiles(images, y, pred, FIG / "profile_235.png")

    # CPT sparsity summary for the baseline.
    sparsity = []
    for feature in sorted({row["feature"] for row in support_rows}, key=H04_NAMES.index):
        subset = [row for row in support_rows if row["feature"] == feature]
        sparsity.append({
            "feature": feature,
            "records": len(subset),
            "zero_support_classes": int(sum(row["zero_support_classes"] for row in subset)),
            "low_support_classes_lt5": int(sum(row["low_support_classes_lt5"] for row in subset)),
            "zero_child_cells": int(sum(row["zero_child_cells"] for row in subset)),
        })
    csvw(OUT / "cpt_sparsity_summary.csv", sparsity)

    summary = {
        "status": "completed",
        "dataset": "official MNIST fixed 54k training subset",
        "split_seed": core.SEED,
        "protocol": "3-fold OOF; discretisation and CPT fitted on the two training folds only",
        "baseline": "H04 + D6b + FI-MDL(max_states=4) + alpha=1.0",
        "metrics": result,
        "confusions": rows,
        "official_test_used": False,
        "feature_matrix": str(OUT / "feature_matrix_v0_4.npz"),
        "new_feature_count": len(BULGE_NAMES),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
