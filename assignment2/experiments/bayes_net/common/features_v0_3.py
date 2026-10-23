"""Shared feature definitions for V0.3 experiments.

The ``v02_compatible_bulge`` function intentionally reproduces the U/L
implementation used by the frozen V0.2 experiment scripts.  Keep the frozen
V0.2 scripts unchanged; V0.3 code should import this module instead of
duplicating feature formulas.
"""

from __future__ import annotations

import numpy as np


THRESHOLD_V02 = 64


def v02_compatible_bulge(images: np.ndarray, threshold: int = THRESHOLD_V02) -> np.ndarray:
    """Return the frozen V0.2 ``[upper_lateral_bulge, lower_lateral_bulge]``.

    This is a faithful copy of the historical calculation:

    * threshold the 28x28 image at 64 by default;
    * process rows [0:14] and [14:28] separately;
    * keep only rows containing foreground;
    * split valid rows into three groups;
    * use median left/right foreground boundaries per group;
    * normalize by the full-image foreground bounding-box width;
    * return 0 for a half with fewer than six valid rows.
    """
    out = []
    for image in np.asarray(images):
        binary = image >= threshold
        rows_all, cols_all = np.where(binary)
        box_width = np.ptp(cols_all) + 1 if len(cols_all) else 1
        half_values = []

        for start, stop in ((0, 14), (14, 28)):
            valid_rows = np.flatnonzero(binary[start:stop].any(1)) + start
            if len(valid_rows) < 6:
                half_values.append(0.0)
                continue

            left_boundaries = []
            right_boundaries = []
            for group in np.array_split(valid_rows, 3):
                foreground_columns = [np.flatnonzero(binary[row]) for row in group]
                left_boundaries.append(
                    np.median([columns.min() for columns in foreground_columns])
                )
                right_boundaries.append(
                    np.median([columns.max() for columns in foreground_columns])
                )

            value = (
                right_boundaries[1]
                - (right_boundaries[0] + right_boundaries[2]) / 2
                - ((left_boundaries[0] + left_boundaries[2]) / 2 - left_boundaries[1])
            ) / max(1, box_width)
            half_values.append(float(value))

        out.append(half_values)

    return np.asarray(out)


__all__ = ["THRESHOLD_V02", "v02_compatible_bulge"]
