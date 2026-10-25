"""Draw the V0.5 DAG and a feature-geometry illustration for the report."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
for path in (ROOT / "src", ROOT / "experiments" / "bayes_net" / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from bayes_net_v0_5 import DAG_EDGES, FEATURE_NAMES  # noqa: E402
from bayes_net_features_v0_5 import (  # noqa: E402
    _background_components,
    _neighbour_count,
    _zhang_suen,
)
from v0_4_core import load_base  # noqa: E402

SHORT = {
    "endpoint_bottom_share": "Ebs",
    "vertical_runs_middle": "V",
    "endpoint_mean_y": "Emy",
    "left_vertical_coverage": "Lvc",
    "waist_ratio": "WR",
    "lower_right_bulge": "LR",
    "upper_left_bulge": "UL",
    "horizontal_runs_bottom": "Hb",
    "upper_horizontal_gradient_share": "Tu",
    "largest_hole_centroid_y": "Hcy",
    "upper_right_slope": "URs",
    "lower_left_bulge": "LL",
}

# Layered (rank) layout: chains run downward, so the six feature edges are
# long vertical arrows and the grey Y-fan stays short.
Y_POS = (0.5, 0.90)
R1, R2, R3 = 0.62, 0.37, 0.13
BOX_W, BOX_H = 0.105, 0.095

NODES = {
    # rank 1: chain roots and singletons
    "vertical_runs_middle":         (0.08, R1),
    "upper_left_bulge":             (0.26, R1),
    "left_vertical_coverage":       (0.45, R1),
    "upper_horizontal_gradient_share": (0.625, R1),
    "endpoint_mean_y":              (0.79, R1),
    "upper_right_slope":            (0.92, R1),
    # rank 2
    "largest_hole_centroid_y":      (0.17, R2),
    "waist_ratio":                  (0.3525, R2),
    "horizontal_runs_bottom":       (0.5375, R2),
    "lower_right_bulge":            (0.7075, R2),
    # rank 3
    "endpoint_bottom_share":        (0.17, R3),
    "lower_left_bulge":             (0.435, R3),
}

FAMILIES = {
    "runs":     ("#ddeaf7", "#2c5f8a", ["vertical_runs_middle", "upper_horizontal_gradient_share", "horizontal_runs_bottom"]),
    "contour":  ("#f3e3fb", "#6a4a8c", ["upper_left_bulge", "lower_left_bulge", "lower_right_bulge", "waist_ratio", "upper_right_slope"]),
    "hole":     ("#ddf2e0", "#2e7d4f", ["largest_hole_centroid_y"]),
    "endpoint": ("#fdeada", "#b06a1e", ["endpoint_bottom_share", "endpoint_mean_y"]),
    "coverage": ("#dcf0ef", "#1e6e6a", ["left_vertical_coverage"]),
}
FAMILY_OF = {n: fam for fam, (_, _, members) in FAMILIES.items() for n in members}
FAMILY_CN = {
    "runs": "runs（扫描段数）",
    "contour": "contour（轮廓）",
    "hole": "hole（孔洞）",
    "endpoint": "endpoint（端点）",
    "coverage": "coverage（覆盖）",
}


# Nodes whose full feature name does not fit the standard box get a wider box
# and a larger name font instead of being shrunk into illegibility.
WIDE_BOX_W = {"upper_horizontal_gradient_share": 0.155}
NAME_FONT = {"upper_horizontal_gradient_share": 7.6}


def _draw_node(ax, name, x, y):
    fill, edge, _ = FAMILIES[FAMILY_OF[name]]
    box_w = WIDE_BOX_W.get(name, BOX_W)
    ax.add_patch(FancyBboxPatch((x - box_w / 2, y - BOX_H / 2), box_w, BOX_H,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                facecolor=fill, edgecolor=edge, linewidth=1.1,
                                zorder=3))
    ax.text(x, y + 0.018, SHORT[name], ha="center", va="center",
            fontsize=13, fontweight="bold", color="#1a1a2e", zorder=4)
    ax.text(x, y - 0.026, name, ha="center", va="center",
            fontsize=NAME_FONT.get(name, 5.6), color="#555555", zorder=4)


def draw_dag(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(*Y_POS, "Y (digit class)", ha="center", va="center", fontsize=15,
            fontweight="bold", zorder=4,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f2c14e", edgecolor="black"))

    for name, (x, y) in NODES.items():
        _draw_node(ax, name, x, y)

    # grey root-to-feature edges; start points sweep left->right in the same
    # order as the targets so the fan does not cross itself
    for k, (name, (x, y)) in enumerate(sorted(NODES.items(), key=lambda kv: kv[1][0])):
        sx = 0.5 + (k - (len(NODES) - 1) / 2) * 0.012
        rad = 0.0
        if y < R1 - 0.01:  # deeper nodes: aim through the rank-1 gaps
            rad = {"largest_hole_centroid_y": -0.22, "waist_ratio": -0.16,
                   "horizontal_runs_bottom": 0.0, "lower_right_bulge": 0.28,
                   "endpoint_bottom_share": -0.30, "lower_left_bulge": -0.18}[name]
        ax.add_patch(FancyArrowPatch((sx, Y_POS[1] - 0.055), (x, y + BOX_H / 2),
                                     arrowstyle="-|>", mutation_scale=9,
                                     color="#9aa7b4", linewidth=1.0, alpha=0.55,
                                     connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=0, shrinkB=0, zorder=1))

    # red feature edges: parent box bottom -> child box top
    for parent, child in DAG_EDGES:
        x1, y1 = NODES[parent]
        x2, y2 = NODES[child]
        ax.add_patch(FancyArrowPatch((x1, y1 - BOX_H / 2), (x2, y2 + BOX_H / 2),
                                     arrowstyle="-|>", mutation_scale=16,
                                     color="#b23a48", linewidth=2.4,
                                     connectionstyle="arc3,rad=0.10"
                                     if parent == "left_vertical_coverage" and child == "lower_right_bulge"
                                     else "arc3,rad=0.0",
                                     shrinkA=0, shrinkB=0, zorder=2))

    # family legend, bottom-right (fills the empty corner)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=fill, edgecolor=edge)
               for fam, (fill, edge, _) in FAMILIES.items()]
    labels = [FAMILY_CN[fam] for fam in FAMILIES]
    ax.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.995, 0.02),
              fontsize=9, frameon=True, framealpha=0.95, handlelength=1.2,
              handleheight=1.0, borderpad=0.6)

    ax.text(0.5, 0.015,
            "灰色箭头：Y → 每个特征（12 条）。红色箭头：六条特征间有向边。节点底色对应特征族（定义见表 2）。",
            ha="center", fontsize=10, color="#333333")
    ax.set_title("V0.5 hand-specified Bayesian network (D6-Laplace)", fontsize=14)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _largest_hole_centroid(binary: np.ndarray):
    components = _background_components(binary)
    if not components:
        return None
    pixels = max(components, key=len)
    if len(pixels) < 4:
        return None
    return float(pixels[:, 1].mean()), float(pixels[:, 0].mean())


def draw_feature_illustration(images, labels, path: Path) -> None:
    rng = np.random.default_rng(2024591037)
    # 4 and 9 must show an enclosed hole (the green centroid is the point of
    # the panel); 5 is picked hole-free, which is itself informative.
    chosen = []
    for digit, want_hole in ((4, True), (9, True), (5, False)):
        indices = np.flatnonzero(labels == digit)
        rng.shuffle(indices)
        picked = None
        for index in indices:
            binary = images[index].astype(float) >= 64
            has_hole = _largest_hole_centroid(binary) is not None
            if has_hole == want_hole:
                picked = int(index)
                break
        if picked is None:
            picked = int(indices[0])
        chosen.append(picked)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.1))
    for column, index in enumerate(chosen):
        image = images[index].astype(float)
        binary = image >= 64
        rows, cols = np.where(binary)
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        height = r1 - r0 + 1
        width = c1 - c0 + 1

        ax = axes[0, column]
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=255)
        ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), width, height, fill=False,
                                   edgecolor="#1f77b4", linewidth=1.2))
        for start, stop, color in ((0.0, 1.0 / 6.0, "#2ca02c"),
                                   (1.0 / 6.0, 5.0 / 6.0, "#9467bd"),
                                   (5.0 / 6.0, 1.0, "#ff7f0e")):
            y0 = r0 + height * start - 0.5
            y1 = r0 + height * stop - 0.5
            ax.axhspan(y0, y1, color=color, alpha=0.10)
        for start, stop, color in ((0.0, 1.0 / 6.0, "#17becf"), (5.0 / 6.0, 1.0, "#e377c2")):
            x0 = c0 + width * start - 0.5
            x1 = c0 + width * stop - 0.5
            ax.axvspan(x0, x1, color=color, alpha=0.12)
        ax.set_title(f"digit {int(labels[index])}: bbox and coverage bands", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

        ax = axes[1, column]
        ax.imshow(binary, cmap="gray_r", vmin=0, vmax=1)
        skeleton = _zhang_suen(binary)
        neighbours = _neighbour_count(skeleton)
        endpoints = skeleton & (neighbours == 1)
        yy, xx = np.where(skeleton)
        ax.scatter(xx, yy, s=2, color="#1f77b4", alpha=0.7, label="skeleton")
        yy, xx = np.where(endpoints)
        ax.scatter(xx, yy, s=34, color="#d62728", zorder=3, label="endpoints")
        centroid = _largest_hole_centroid(binary)
        if centroid is not None:
            # filled dot with a white rim and halo so it stays visible over ink
            ax.scatter([centroid[0]], [centroid[1]], s=340, marker="o",
                       facecolor="none", edgecolor="#2ca02c", linewidths=1.4,
                       alpha=0.55, zorder=4)
            ax.scatter([centroid[0]], [centroid[1]], s=90, marker="o",
                       facecolor="#2ca02c", edgecolor="white", linewidths=1.2,
                       zorder=5, label="largest hole centroid")
        ax.set_title(f"digit {int(labels[index])}: skeleton, ends, hole", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        if column == 0:
            ax.legend(loc="lower left", fontsize=6, framealpha=0.9)
    fig.suptitle(
        "V0.5 measurements: coverage bands (top), skeleton endpoints (red) and "
        "largest-hole centroid (green)", fontsize=10
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    (ROOT / "figures").mkdir(exist_ok=True)
    (HERE).mkdir(parents=True, exist_ok=True)
    draw_dag(ROOT / "figures" / "bayes_net_dag.png")
    draw_dag(HERE / "bayes_net_dag_v0_5.png")
    _, _, images, labels, _ = load_base()
    draw_feature_illustration(images, labels, ROOT / "figures" / "feature_illustration.png")
    draw_feature_illustration(images, labels, HERE / "feature_illustration_v0_5.png")
    print("wrote DAG and feature illustration")


if __name__ == "__main__":
    main()
