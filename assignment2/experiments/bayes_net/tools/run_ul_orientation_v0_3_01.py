from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
OUT = ROOT / "experiments" / "bayes_net" / "v0_3" / "diagnostics" / "ul_orientation_v0_3_01"
COMMON = ROOT / "experiments" / "bayes_net" / "common"
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(COMMON))
from mnist_loader import _read_idx  # noqa: E402
from features_v0_3 import v02_compatible_bulge  # noqa: E402


SEED = 2024591037
CLASSES = (2, 3, 5)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(values: np.ndarray, labels: np.ndarray) -> list[dict]:
    rows = []
    for feature_index, feature_name in enumerate(("U", "L")):
        for label in CLASSES:
            x = values[labels == label, feature_index]
            rows.append({
                "feature": feature_name,
                "digit": label,
                "n": len(x),
                "mean": float(np.mean(x)),
                "median": float(np.median(x)),
                "q25": float(np.quantile(x, 0.25)),
                "q75": float(np.quantile(x, 0.75)),
                "negative_fraction": float(np.mean(x < 0)),
                "zero_fraction": float(np.mean(x == 0)),
                "positive_fraction": float(np.mean(x > 0)),
            })
    return rows


def sign_name(value: float) -> str:
    return "negative" if value < 0 else "zero" if value == 0 else "positive"


def select_examples(images: np.ndarray, labels: np.ndarray, values: np.ndarray) -> list[dict]:
    rng = np.random.default_rng(SEED)
    selected = []
    for digit in CLASSES:
        digit_indices = np.flatnonzero(labels == digit)
        candidates: list[tuple[str, int]] = []
        for feature_index, feature_name in enumerate(("U", "L")):
            x = values[digit_indices, feature_index]
            for kind, mask in (
                ("negative", x < 0),
                ("zero_or_near_zero", np.abs(x) <= 0.01),
                ("positive", x > 0),
            ):
                available = digit_indices[mask]
                if len(available):
                    candidates.append((f"{feature_name}_{kind}", int(available[np.argmin(np.abs(values[available, feature_index]))])))
        # Add the most extreme joint-sign examples, with deterministic tie-breaking.
        for sign_pair in (("negative", "negative"), ("negative", "positive"), ("positive", "negative"), ("positive", "positive")):
            mask = np.array([sign_name(u) == sign_pair[0] and sign_name(l) == sign_pair[1] for u, l in values[digit_indices]])
            available = digit_indices[mask]
            if len(available):
                scores = np.abs(values[available, 0]) + np.abs(values[available, 1])
                candidates.append((f"joint_{sign_pair[0]}_{sign_pair[1]}", int(available[np.argmax(scores)])))
        seen = set()
        for reason, index in candidates:
            if index in seen:
                continue
            seen.add(index)
            selected.append({
                "index": index,
                "digit": int(labels[index]),
                "reason": reason,
                "U": float(values[index, 0]),
                "L": float(values[index, 1]),
            })
    return selected


def make_figures(values: np.ndarray, labels: np.ndarray, images: np.ndarray) -> None:
    colors = {2: "#d62728", 3: "#2ca02c", 5: "#1f77b4"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for j, feature in enumerate(("U", "L")):
        axes[j].boxplot([values[labels == digit, j] for digit in CLASSES], labels=[str(d) for d in CLASSES], showfliers=False)
        axes[j].axhline(0, color="black", linewidth=0.8)
        axes[j].set_title(f"{feature} distribution")
        axes[j].set_xlabel("digit")
        axes[j].set_ylabel("raw continuous value")
    fig.tight_layout()
    fig.savefig(OUT / "ul_distributions.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for digit in CLASSES:
        mask = labels == digit
        ax.scatter(values[mask, 0], values[mask, 1], s=4, alpha=0.18, c=colors[digit], label=str(digit), rasterized=True)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlabel("U: upper_lateral_bulge")
    ax.set_ylabel("L: lower_lateral_bulge")
    ax.set_title("Raw U/L values for digits 2, 3, and 5")
    ax.legend(title="label")
    fig.tight_layout()
    fig.savefig(OUT / "ul_joint_scatter.png", dpi=160)
    plt.close(fig)


def make_montage(images: np.ndarray, examples: list[dict]) -> None:
    # Keep the visual audit intentionally small: 3 rows, 6 examples per digit.
    chosen = []
    for digit in CLASSES:
        chosen.extend([row for row in examples if row["digit"] == digit][:6])
    fig, axes = plt.subplots(3, 6, figsize=(12, 6.8))
    for ax, row in zip(axes.ravel(), chosen):
        ax.imshow(images[row["index"]], cmap="gray_r", vmin=0, vmax=255)
        ax.set_title(f'{row["digit"]}  U={row["U"]:.3f}\nL={row["L"]:.3f}', fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Representative raw MNIST samples; selection reasons are in examples.csv", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "representative_samples.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    images = _read_idx(DATA / "train-images-idx3-ubyte.gz")
    labels = _read_idx(DATA / "train-labels-idx1-ubyte.gz").astype(int)
    split = np.load(DATA / "splits" / "train_indices.npy")
    images = images[split]
    labels = labels[split]
    mask = np.isin(labels, CLASSES)
    images235, labels235 = images[mask], labels[mask]
    values = v02_compatible_bulge(images235)
    assert values.shape == (len(images235), 2)
    assert np.isfinite(values).all()

    write_csv(OUT / "ul_summary.csv", summary_rows(values, labels235))
    sign_rows = []
    for digit in CLASSES:
        x = values[labels235 == digit]
        for u_sign in ("negative", "zero", "positive"):
            for l_sign in ("negative", "zero", "positive"):
                count = sum(sign_name(u) == u_sign and sign_name(l) == l_sign for u, l in x)
                sign_rows.append({"digit": digit, "U_sign": u_sign, "L_sign": l_sign, "n": count, "fraction_within_digit": count / len(x)})
    write_csv(OUT / "ul_sign_combinations.csv", sign_rows)
    examples = select_examples(images235, labels235, values)
    write_csv(OUT / "examples.csv", examples)
    make_figures(values, labels235, images235)
    make_montage(images235, examples)

    report = {
        "status": "completed",
        "protocol": {
            "source": "official MNIST training set",
            "fixed_split_size": int(len(split)),
            "analyzed_digits": list(CLASSES),
            "analyzed_samples": int(len(images235)),
            "threshold": 64,
            "feature_function": "experiments/bayes_net/common/features_v0_3.py:v02_compatible_bulge",
            "official_test_used": False,
            "model_trained": False,
            "dag_changed": False,
            "discretization_used": False,
        },
        "outputs": ["ul_summary.csv", "ul_sign_combinations.csv", "examples.csv", "ul_distributions.png", "ul_joint_scatter.png", "representative_samples.png"],
        "interpretation_scope": "Statistics describe raw U/L values; visual direction claims require manual inspection of representative_samples.png.",
    }
    (OUT / "config.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
