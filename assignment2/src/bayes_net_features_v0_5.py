"""V0.5 candidate features: hole geometry, stroke endpoints and openness.

The V0.4 model only knows *whether* a hole exists and how large the largest
hole is (``hole_count``, ``largest_hole_bbox_ratio``).  It does not know
*where* the hole sits, how elongated it is, how many significant holes there
are, or where the strokes terminate.  Those are precisely the cues that
separate the remaining confusion pairs:

* 4 vs 9: 4 has a small triangular upper hole and free stroke ends;
* 7 vs 9: 9 has an upper loop and one lower endpoint;
* 8 vs 9: 8 has two significant holes;
* 2 vs 8: 2 has no significant hole, while tiny threshold-noise holes were
  previously counted as loops by ``hole_count``;
* 3 vs 5: 5 has a full top bar and a closed lower-left bowl.

Every measurement is label-free and normalised by the foreground bounding
box.  The module is NumPy-only; it deliberately does not depend on SciPy,
scikit-image or any automatic structure-learning package.
"""

from __future__ import annotations

import numpy as np

THRESHOLD_V05 = 64.0
MIN_HOLE_AREA = 4
MAX_ENDPOINTS = 6
MAX_JUNCTIONS = 8

NEW_FEATURE_NAMES = (
    "significant_hole_count",
    "hole_area_total_ratio",
    "largest_hole_centroid_y",
    "largest_hole_centroid_x",
    "largest_hole_aspect",
    "hole_vertical_balance",
    "upper_loop_flag",
    "lower_loop_flag",
    "skeleton_endpoint_count",
    "endpoint_top_share",
    "endpoint_bottom_share",
    "skeleton_junction_count",
    "skeleton_length_ratio",
    "top_bar_coverage",
    "bottom_bar_coverage",
    "left_vertical_coverage",
    "right_vertical_coverage",
    "endpoint_mean_y",
)


def _as_images(X: np.ndarray) -> np.ndarray:
    values = np.asarray(X)
    if values.ndim == 2 and values.shape[1] == 784:
        values = values.reshape(-1, 28, 28)
    if values.ndim != 3 or values.shape[1:] != (28, 28):
        raise ValueError("X must have shape (n_samples, 784) or (n_samples, 28, 28)")
    return values


# ---------------------------------------------------------------------------
# Hole geometry
# ---------------------------------------------------------------------------

def _background_components(binary: np.ndarray) -> list[np.ndarray]:
    """Return 4-connected background components that do not touch the border.

    The implementation mirrors ``scipy.ndimage.label`` with a cross-shaped
    structuring element, but only uses NumPy so the submission runs with the
    declared NumPy dependency.
    """
    background = ~binary
    seen = np.zeros_like(background, dtype=bool)
    rows, cols = background.shape
    components: list[np.ndarray] = []

    # Flood fill from every border pixel first: those components are outside.
    stack: list[tuple[int, int]] = []
    for r in range(rows):
        for c in (0, cols - 1):
            if background[r, c] and not seen[r, c]:
                seen[r, c] = True
                stack.append((r, c))
    for c in range(cols):
        for r in (0, rows - 1):
            if background[r, c] and not seen[r, c]:
                seen[r, c] = True
                stack.append((r, c))
    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and background[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                stack.append((nr, nc))

    for r in range(rows):
        for c in range(cols):
            if not background[r, c] or seen[r, c]:
                continue
            seen[r, c] = True
            stack = [(r, c)]
            pixels: list[tuple[int, int]] = []
            while stack:
                cr, cc = stack.pop()
                pixels.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and background[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        stack.append((nr, nc))
            components.append(np.asarray(pixels, dtype=np.int64))
    return components


def _hole_geometry(binary: np.ndarray) -> list[float]:
    rows_all, cols_all = np.where(binary)
    if len(rows_all) == 0:
        return [0.0] * 8
    r0, r1 = int(rows_all.min()), int(rows_all.max())
    c0, c1 = int(cols_all.min()), int(cols_all.max())
    height = float(max(1, r1 - r0 + 1))
    width = float(max(1, c1 - c0 + 1))
    box_area = height * width
    mid_y = (r0 + r1) / 2.0

    holes = []
    for pixels in _background_components(binary):
        if len(pixels) < MIN_HOLE_AREA:
            continue
        rr = pixels[:, 0]
        cc = pixels[:, 1]
        holes.append({
            "area": int(len(pixels)),
            "cy": float(rr.mean()),
            "cx": float(cc.mean()),
            "h": int(rr.max() - rr.min() + 1),
            "w": int(cc.max() - cc.min() + 1),
        })

    if not holes:
        return [0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0]

    total_area = float(sum(hole["area"] for hole in holes))
    largest = max(holes, key=lambda hole: hole["area"])
    upper_area = float(sum(hole["area"] for hole in holes if hole["cy"] < mid_y))
    lower_area = total_area - upper_area

    return [
        float(len(holes)),
        total_area / box_area,
        (largest["cy"] - r0) / max(1.0, height - 1.0),
        (largest["cx"] - c0) / max(1.0, width - 1.0),
        min(4.0, largest["h"] / max(1.0, float(largest["w"]))),
        (lower_area - upper_area) / max(1.0, total_area),
        1.0 if upper_area > 0.0 else 0.0,
        1.0 if lower_area > 0.0 else 0.0,
    ]


# ---------------------------------------------------------------------------
# Skeleton, endpoints and junctions
# ---------------------------------------------------------------------------

def _zhang_suen(image: np.ndarray, max_iterations: int = 100) -> np.ndarray:
    """Zhang-Suen thinning (NumPy, deterministic, no external library)."""
    skeleton = image.copy()
    for _ in range(max_iterations):
        changed = False
        for step in (0, 1):
            padded = np.pad(skeleton, 1)
            centre = padded[1:-1, 1:-1]
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = (p2.astype(np.int16) + p3 + p4 + p5 + p6 + p7 + p8 + p9)
            transitions = (
                ((~p2) & p3).astype(np.int16) + ((~p3) & p4)
                + ((~p4) & p5) + ((~p5) & p6)
                + ((~p6) & p7) + ((~p7) & p8)
                + ((~p8) & p9) + ((~p9) & p2)
            )
            if step == 0:
                removable = (
                    centre & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1)
                    & (~(p2 & p4 & p6)) & (~(p4 & p6 & p8))
                )
            else:
                removable = (
                    centre & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1)
                    & (~(p2 & p4 & p8)) & (~(p2 & p6 & p8))
                )
            if removable.any():
                skeleton &= ~removable
                changed = True
        if not changed:
            break
    return skeleton


def _neighbour_count(skeleton: np.ndarray) -> np.ndarray:
    padded = np.pad(skeleton, 1).astype(np.int16)
    return (
        padded[:-2, 1:-1] + padded[:-2, 2:] + padded[1:-1, 2:] + padded[2:, 2:]
        + padded[2:, 1:-1] + padded[2:, :-2] + padded[1:-1, :-2] + padded[:-2, :-2]
    )


def _junction_clusters(skeleton: np.ndarray, neighbours: np.ndarray) -> int:
    """Count 8-connected clusters of branch pixels (raw counts are inflated)."""
    mask = skeleton & (neighbours >= 3)
    if not mask.any():
        return 0
    seen = np.zeros_like(mask, dtype=bool)
    rows, cols = mask.shape
    count = 0
    for r, c in zip(*np.where(mask)):
        if seen[r, c]:
            continue
        count += 1
        stack = [(int(r), int(c))]
        seen[r, c] = True
        while stack:
            cr, cc = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        stack.append((nr, nc))
    return count


def _endpoint_features(binary: np.ndarray) -> list[float]:
    rows_all, cols_all = np.where(binary)
    if len(rows_all) == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.5]
    r0, r1 = int(rows_all.min()), int(rows_all.max())
    c0, c1 = int(cols_all.min()), int(cols_all.max())
    height = float(max(1, r1 - r0 + 1))
    width = float(max(1, c1 - c0 + 1))

    skeleton = _zhang_suen(binary)
    neighbours = _neighbour_count(skeleton)
    endpoint_mask = skeleton & (neighbours == 1)
    endpoints = np.argwhere(endpoint_mask)
    count = len(endpoints)
    if count:
        ys = (endpoints[:, 0] - r0) / max(1.0, height - 1.0)
        top_share = float(np.mean(ys < 1.0 / 3.0))
        bottom_share = float(np.mean(ys > 2.0 / 3.0))
        mean_y = float(ys.mean())
    else:
        top_share = bottom_share = 0.0
        mean_y = 0.5

    junctions = _junction_clusters(skeleton, neighbours)
    length_ratio = float(skeleton.sum()) / max(height, width)
    return [
        float(min(count, MAX_ENDPOINTS)),
        top_share,
        bottom_share,
        float(min(junctions, MAX_JUNCTIONS)),
        length_ratio,
        mean_y,
    ]


# ---------------------------------------------------------------------------
# Bar and side coverage
# ---------------------------------------------------------------------------

def _coverage_features(binary: np.ndarray) -> list[float]:
    rows_all, cols_all = np.where(binary)
    if len(rows_all) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    r0, r1 = int(rows_all.min()), int(rows_all.max())
    c0, c1 = int(cols_all.min()), int(cols_all.max())
    height = r1 - r0 + 1
    width = c1 - c0 + 1

    top_stop = min(r1 + 1, r0 + max(1, int(round(height / 6.0))))
    bottom_start = max(r0, r1 + 1 - max(1, int(round(height / 6.0))))
    left_stop = min(c1 + 1, c0 + max(1, int(round(width / 6.0))))
    right_start = max(c0, c1 + 1 - max(1, int(round(width / 6.0))))

    top = binary[r0:top_stop, c0:c1 + 1]
    bottom = binary[bottom_start:r1 + 1, c0:c1 + 1]
    left = binary[r0:r1 + 1, c0:left_stop]
    right = binary[r0:r1 + 1, right_start:c1 + 1]
    return [
        float(top.any(axis=0).mean()) if top.size else 0.0,
        float(bottom.any(axis=0).mean()) if bottom.size else 0.0,
        float(left.any(axis=1).mean()) if left.size else 0.0,
        float(right.any(axis=1).mean()) if right.size else 0.0,
    ]


# ---------------------------------------------------------------------------
# Public extraction
# ---------------------------------------------------------------------------

def extract_v05_new_continuous(X: np.ndarray, threshold: float = THRESHOLD_V05) -> np.ndarray:
    """Return the 18 V0.5 candidate features for each image."""
    images = _as_images(X)
    output = np.zeros((len(images), len(NEW_FEATURE_NAMES)), dtype=np.float64)
    for i, image in enumerate(images):
        binary = image >= threshold
        output[i, 0:8] = _hole_geometry(binary)
        output[i, 8:14] = _endpoint_features(binary)
        output[i, 14:18] = _coverage_features(binary)
    return output


__all__ = [
    "THRESHOLD_V05", "MIN_HOLE_AREA", "NEW_FEATURE_NAMES",
    "extract_v05_new_continuous",
]
