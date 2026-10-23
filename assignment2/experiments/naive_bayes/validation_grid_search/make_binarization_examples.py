"""Create a compact visual comparison of two MNIST binarization thresholds."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]
MNIST_DIR = ROOT / "assignment2-data" / "assignment2-data" / "mnist"
OUTPUT_PATH = Path(__file__).resolve().parent / "visualizations" / "binarization_threshold_64_128.png"
EXAMPLE_LABELS = (0, 3, 7, 9)


def main() -> None:
    loader_path = MNIST_DIR / "mnist_loader.py"
    spec = importlib.util.spec_from_file_location("mnist_loader_for_figure", loader_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load MNIST reader from {loader_path}")
    loader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loader
    spec.loader.exec_module(loader)
    _, _, X_val, y_val, _, _ = loader.load_mnist_with_validation(MNIST_DIR)

    figure, axes = plt.subplots(len(EXAMPLE_LABELS), 3, figsize=(6.6, 8.5), constrained_layout=True)
    for row, label in enumerate(EXAMPLE_LABELS):
        image = X_val[y_val == label][0]
        panels = (image, image > 64, image > 128)
        titles = (f"Original: digit {label}", "Binarized: threshold 64", "Binarized: threshold 128")
        for column, (panel, title) in enumerate(zip(panels, titles)):
            axes[row, column].imshow(panel, cmap="gray", vmin=0, vmax=255 if column == 0 else 1)
            axes[row, column].set_title(title, fontsize=10)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
