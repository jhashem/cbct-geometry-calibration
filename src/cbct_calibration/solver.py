"""Nonlinear least-squares geometric calibration from multi-view bead trajectories."""

import numpy as np
from scipy.optimize import least_squares
from .geometry import ConeBeamGeometry, project_points


def calibrate_geometry(
    observed_uv: np.ndarray,
    bead_centers_xyz: np.ndarray,
    gantry_angles_rad: np.ndarray,
    initial_geom: ConeBeamGeometry,
) -> ConeBeamGeometry:
    """Estimate CBCT detector alignment parameters from observed bead trajectories.

    Parameters
    ----------
    observed_uv : np.ndarray
        Measured pixel centroids of shape (num_views, num_beads, 2).
    bead_centers_xyz : np.ndarray
        Known 3D phantom bead coordinates of shape (num_beads, 3).
    gantry_angles_rad : np.ndarray
        Turntable rotation angles of shape (num_views,).
    initial_geom : ConeBeamGeometry
        Nominal scanner geometry providing fixed detector dimensions/pitch and initial guess.
"""
    obs = np.asarray(observed_uv, dtype=float)
    angles = np.asarray(gantry_angles_rad, dtype=float)
    beads = np.asarray(bead_centers_xyz, dtype=float)

    if obs.shape != (len(angles), len(beads), 2):
        raise ValueError("observed_uv shape must match (num_views, num_beads, 2).")

    x0 = np.array(
        [
            initial_geom.sdd,
            initial_geom.sod,
            initial_geom.u_offset_px,
            initial_geom.v_offset_px,
            initial_geom.in_plane_skew_rad,
        ],
        dtype=float,
    )

    def residuals(params: np.ndarray) -> np.ndarray:
        cand = ConeBeamGeometry(
            sdd=float(params[0]),
            sod=float(params[1]),
            pixel_pitch_u=initial_geom.pixel_pitch_u,
            pixel_pitch_v=initial_geom.pixel_pitch_v,
            det_rows=initial_geom.det_rows,
            det_cols=initial_geom.det_cols,
            u_offset_px=float(params[2]),
            v_offset_px=float(params[3]),
            in_plane_skew_rad=float(params[4]),
            out_of_plane_tilt_rad=initial_geom.out_of_plane_tilt_rad,
        )
        pred = np.stack([project_points(beads, ang, cand) for ang in angles], axis=0)
        return (pred - obs).ravel()

    res = least_squares(residuals, x0, method="lm")
    if not res.success:
        raise RuntimeError(f"Calibration optimization failed to converge: {res.message}")

    p = res.x
    return ConeBeamGeometry(
        sdd=float(p[0]),
        sod=float(p[1]),
        pixel_pitch_u=initial_geom.pixel_pitch_u,
        pixel_pitch_v=initial_geom.pixel_pitch_v,
        det_rows=initial_geom.det_rows,
        det_cols=initial_geom.det_cols,
        u_offset_px=float(p[2]),
        v_offset_px=float(p[3]),
        in_plane_skew_rad=float(p[4]),
        out_of_plane_tilt_rad=initial_geom.out_of_plane_tilt_rad,
    )
