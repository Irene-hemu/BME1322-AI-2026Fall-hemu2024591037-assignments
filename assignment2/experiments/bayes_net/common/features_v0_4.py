"""V0.4 opening-direction and contour-trajectory features.

All features are computed from the binary image at a fixed threshold and are
expressed in coordinates relative to the foreground bounding box, so that
translation and digit size do not dominate the measurement.  The V0.2 U/L
feature combined left and right boundary deviations into one signed number;
the V0.4 bulges keep the two sides separate, which is the representation
change motivated by the V0.3-01 diagnostic.

No feature in this module uses labels.
"""

from __future__ import annotations

import numpy as np


THRESHOLD_V04 = 64
BULGE_NAMES = (
    "upper_left_bulge", "upper_right_bulge",
    "lower_left_bulge", "lower_right_bulge",
    "upper_left_gap", "upper_right_gap",
    "lower_left_gap", "lower_right_gap",
    "top_span_ratio", "bottom_span_ratio", "mid_span_ratio",
    "waist_ratio", "top_bottom_span_ratio",
    "centroid_x_top", "centroid_x_mid", "centroid_x_bottom",
    "centroid_y_left", "centroid_y_mid", "centroid_y_right",
    "top_lr_balance", "bottom_lr_balance",
    "upper_left_ink_share", "lower_left_ink_share",
)


def _band_medians(values: np.ndarray, n_bands: int) -> list[float]:
    if len(values) == 0:
        return [0.0] * n_bands
    groups = np.array_split(values, n_bands)
    return [float(np.median(group)) if len(group) else 0.0 for group in groups]


def _trajectory_features(image: np.ndarray, threshold: int = THRESHOLD_V04) -> list[float]:
    binary = np.asarray(image) >= threshold
    rows_all, cols_all = np.where(binary)
    if len(rows_all) == 0:
        return [0.0] * len(BULGE_NAMES)

    r0, r1 = int(rows_all.min()), int(rows_all.max())
    c0, c1 = int(cols_all.min()), int(cols_all.max())
    height = r1 - r0 + 1
    width = c1 - c0 + 1
    norm_w = float(max(1, width))

    valid_rows = np.flatnonzero(binary[r0:r1 + 1].any(1)) + r0
    left = np.asarray([np.flatnonzero(binary[row])[0] for row in valid_rows], dtype=float)
    right = np.asarray([np.flatnonzero(binary[row])[-1] for row in valid_rows], dtype=float)
    span = right - left + 1.0

    # Six valid-row groups: three in the upper half, three in the lower half.
    if len(valid_rows) >= 6:
        left_bands = _band_medians(left, 6)
        right_bands = _band_medians(right, 6)
        upper_left_bulge = ((left_bands[0] + left_bands[2]) / 2 - left_bands[1]) / norm_w
        upper_right_bulge = (right_bands[1] - (right_bands[0] + right_bands[2]) / 2) / norm_w
        lower_left_bulge = ((left_bands[3] + left_bands[5]) / 2 - left_bands[4]) / norm_w
        lower_right_bulge = (right_bands[4] - (right_bands[3] + right_bands[5]) / 2) / norm_w
        upper_left_gap = (left_bands[1] - c0) / norm_w
        upper_right_gap = (c1 - right_bands[1]) / norm_w
        lower_left_gap = (left_bands[4] - c0) / norm_w
        lower_right_gap = (c1 - right_bands[4]) / norm_w
    else:
        upper_left_bulge = upper_right_bulge = lower_left_bulge = lower_right_bulge = 0.0
        upper_left_gap = upper_right_gap = lower_left_gap = lower_right_gap = 0.0

    # Span profile at bbox-relative positions.  Empty rows contribute span 0.
    def band_span(start_frac: float, stop_frac: float) -> float:
        start = r0 + int(round(start_frac * height))
        stop = r0 + int(round(stop_frac * height))
        start = min(max(start, r0), r1)
        stop = min(max(stop, start + 1), r1 + 1)
        values = []
        for row in range(start, stop):
            columns = np.flatnonzero(binary[row])
            values.append(float(columns[-1] - columns[0] + 1) if len(columns) else 0.0)
        return float(np.median(values)) if values else 0.0

    top_span = band_span(0.0, 1.0 / 6.0)
    bottom_span = band_span(5.0 / 6.0, 1.0)
    mid_span = band_span(5.0 / 12.0, 7.0 / 12.0)
    top_span_ratio = top_span / norm_w
    bottom_span_ratio = bottom_span / norm_w
    mid_span_ratio = mid_span / norm_w
    waist_ratio = mid_span / max(top_span, bottom_span, 1.0)
    top_bottom_span_ratio = top_span / max(bottom_span, 1.0)

    # Horizontal ink centroid in bbox thirds.
    def centroid_x(start_frac: float, stop_frac: float) -> float:
        start = r0 + int(round(start_frac * height))
        stop = r0 + int(round(stop_frac * height))
        start = min(max(start, r0), r1)
        stop = min(max(stop, start + 1), r1 + 1)
        block = binary[start:stop]
        rr, cc = np.where(block)
        return float(cc.mean() / max(1, width - 1)) if len(cc) else 0.0

    centroid_x_top = centroid_x(0.0, 1.0 / 3.0)
    centroid_x_mid = centroid_x(1.0 / 3.0, 2.0 / 3.0)
    centroid_x_bottom = centroid_x(2.0 / 3.0, 1.0)

    # Vertical ink centroid in bbox thirds, normalized inside the bbox.
    def centroid_y(start_frac: float, stop_frac: float) -> float:
        start = c0 + int(round(start_frac * width))
        stop = c0 + int(round(stop_frac * width))
        start = min(max(start, c0), c1)
        stop = min(max(stop, start + 1), c1 + 1)
        block = binary[r0:r1 + 1, start:stop]
        rr, cc = np.where(block)
        return float(rr.mean() / max(1, height - 1)) if len(rr) else 0.0

    centroid_y_left = centroid_y(0.0, 1.0 / 3.0)
    centroid_y_mid = centroid_y(1.0 / 3.0, 2.0 / 3.0)
    centroid_y_right = centroid_y(2.0 / 3.0, 1.0)

    def lr_balance(start_frac: float, stop_frac: float) -> float:
        start = r0 + int(round(start_frac * height))
        stop = r0 + int(round(stop_frac * height))
        start = min(max(start, r0), r1)
        stop = min(max(stop, start + 1), r1 + 1)
        block = binary[start:stop]
        rr, cc = np.where(block)
        if len(cc) == 0:
            return 0.0
        left_ink = np.count_nonzero(cc < (width - 1) / 2.0)
        right_ink = len(cc) - left_ink
        return float((right_ink - left_ink) / len(cc))

    top_lr_balance = lr_balance(0.0, 1.0 / 3.0)
    bottom_lr_balance = lr_balance(2.0 / 3.0, 1.0)

    def half_left_share(start_row: float, stop_row: float) -> float:
        start = r0 + int(round(start_row * height))
        stop = r0 + int(round(stop_row * height))
        start = min(max(start, r0), r1)
        stop = min(max(stop, start + 1), r1 + 1)
        block = binary[start:stop]
        rr, cc = np.where(block)
        if len(cc) == 0:
            return 0.0
        left_ink = np.count_nonzero(cc < (width - 1) / 2.0)
        return float(left_ink / len(cc))

    upper_left_ink_share = half_left_share(0.0, 0.5)
    lower_left_ink_share = half_left_share(0.5, 1.0)

    return [
        float(upper_left_bulge), float(upper_right_bulge),
        float(lower_left_bulge), float(lower_right_bulge),
        float(upper_left_gap), float(upper_right_gap),
        float(lower_left_gap), float(lower_right_gap),
        float(top_span_ratio), float(bottom_span_ratio), float(mid_span_ratio),
        float(waist_ratio), float(top_bottom_span_ratio),
        float(centroid_x_top), float(centroid_x_mid), float(centroid_x_bottom),
        float(centroid_y_left), float(centroid_y_mid), float(centroid_y_right),
        float(top_lr_balance), float(bottom_lr_balance),
        float(upper_left_ink_share), float(lower_left_ink_share),
    ]


def extract_v04_features(images: np.ndarray, threshold: int = THRESHOLD_V04) -> np.ndarray:
    """Return the V0.4 trajectory features for a stack of 28x28 images."""
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("images must have shape (n, 28, 28)")
    return np.asarray([_trajectory_features(image, threshold) for image in images], dtype=np.float64)


CURVATURE_NAMES = (
    "upper_left_curvature", "upper_right_curvature",
    "lower_left_curvature", "lower_right_curvature",
    "upper_left_slope", "upper_right_slope",
    "lower_left_slope", "lower_right_slope",
)


def _curvature_features(image: np.ndarray, threshold: int = THRESHOLD_V04) -> list[float]:
    """Quadratic boundary coefficients per half, normalised by bbox width.

    For each half of the foreground bounding box, the left and right boundary
    positions are regressed on the normalised row position.  The quadratic
    coefficient measures how strongly the boundary bulges away from a straight
    line (the coarse "opening" of the stroke), and the linear coefficient
    measures its overall lean.  The coefficients are in bbox-width units, so
    translation and digit size are removed.
    """
    binary = np.asarray(image) >= threshold
    rows_all, cols_all = np.where(binary)
    if len(rows_all) == 0:
        return [0.0] * len(CURVATURE_NAMES)
    r0, r1 = int(rows_all.min()), int(rows_all.max())
    c0, c1 = int(cols_all.min()), int(cols_all.max())
    width = float(max(1, c1 - c0 + 1))
    height = r1 - r0 + 1
    values: list[float] = []
    for start_fraction, stop_fraction in ((0.0, 0.5), (0.5, 1.0)):
        start = r0 + int(round(start_fraction * height))
        stop = r0 + int(round(stop_fraction * height))
        start = min(max(start, r0), r1)
        stop = min(max(stop, start + 1), r1 + 1)
        rows = np.flatnonzero(binary[start:stop].any(axis=1)) + start
        left = []
        right = []
        positions = []
        for row in rows:
            columns = np.flatnonzero(binary[row])
            if len(columns):
                left.append((columns[0] - c0) / width)
                right.append((columns[-1] - c0) / width)
                positions.append((row - start) / max(1, stop - start - 1))
        if len(positions) < 3 or np.ptp(positions) == 0:
            values.extend([0.0, 0.0, 0.0, 0.0])
            continue
        r = np.asarray(positions)
        left_coeff = np.polyfit(r, np.asarray(left), 2)
        right_coeff = np.polyfit(r, np.asarray(right), 2)
        values.extend([float(left_coeff[0]), float(right_coeff[0]),
                       float(left_coeff[1]), float(right_coeff[1])])
    # Reorder to the documented names: upper/lower left/right curvature, then slopes.
    upper_left_c, upper_right_c, upper_left_s, upper_right_s = values[:4]
    lower_left_c, lower_right_c, lower_left_s, lower_right_s = values[4:]
    return [upper_left_c, upper_right_c, lower_left_c, lower_right_c,
            upper_left_s, upper_right_s, lower_left_s, lower_right_s]


def extract_curvature_features(images: np.ndarray, threshold: int = THRESHOLD_V04) -> np.ndarray:
    images = np.asarray(images)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("images must have shape (n, 28, 28)")
    return np.asarray([_curvature_features(image, threshold) for image in images], dtype=np.float64)


__all__ = ["THRESHOLD_V04", "BULGE_NAMES", "CURVATURE_NAMES", "extract_v04_features",
           "extract_curvature_features"]
