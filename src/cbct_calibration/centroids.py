"""Sub-pixel intensity-weighted centroid detection for calibration bead projections."""

import numpy as np


def find_weighted_centroid(
    image: np.ndarray,
    threshold: float,
    roi_rows: tuple[int, int] | None = None,
    roi_cols: tuple[int, int] | None = None,
) -> tuple[float, float]:
    """Compute sub-pixel intensity-weighted (u, v) centroid above threshold within an ROI."""
    if image.ndim != 2:
        raise ValueError("Input projection image must be 2D.")

    r0, r1 = roi_rows if roi_rows is not None else (0, image.shape[0])
    c0, c1 = roi_cols if roi_cols is not None else (0, image.shape[1])

    patch = np.asarray(image[r0:r1, c0:c1], dtype=float)
    mask = patch > threshold
    if not np.any(mask):
        raise ValueError("No pixels exceeded threshold in the specified ROI.")

    weights = np.where(mask, patch - threshold, 0.0)
    total_weight = float(np.sum(weights))
    if total_weight <= 0.0:
        raise ValueError("Non-positive integrated intensity above threshold.")

    rows_idx, cols_idx = np.indices(patch.shape, dtype=float)
    v_center = r0 + float(np.sum(rows_idx * weights)) / total_weight
    u_center = c0 + float(np.sum(cols_idx * weights)) / total_weight
    return u_center, v_center


def track_beads_across_orbit(
    projections: np.ndarray,
    threshold: float,
    split_vertical: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Track an upper/lower (or left/right) bead pair across a stack of projections (K, H, W)."""
    if projections.ndim != 3:
        raise ValueError("Expected 3D projection stack of shape (num_views, rows, cols).")

    num_views, rows, cols = projections.shape
    bead1_uv = np.zeros((num_views, 2), dtype=float)
    bead2_uv = np.zeros((num_views, 2), dtype=float)

    for k in range(num_views):
        if split_vertical:
            mid = rows // 2
            bead1_uv[k] = find_weighted_centroid(projections[k], threshold, roi_rows=(0, mid))
            bead2_uv[k] = find_weighted_centroid(projections[k], threshold, roi_rows=(mid, rows))
        else:
            mid = cols // 2
            bead1_uv[k] = find_weighted_centroid(projections[k], threshold, roi_cols=(0, mid))
            bead2_uv[k] = find_weighted_centroid(projections[k], threshold, roi_cols=(mid, cols))

    return bead1_uv, bead2_uv
