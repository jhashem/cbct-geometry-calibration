"""3D cone-beam CT projection geometry and synthetic bead phantom forward projection."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ConeBeamGeometry:
    """Parameterized cone-beam CT scanner geometry (units in mm and radians)."""

    sdd: float  # Source-to-detector distance (mm)
    sod: float  # Source-to-origin/rotation-axis distance (mm)
    pixel_pitch_u: float = 0.2
    pixel_pitch_v: float = 0.2
    det_rows: int = 512
    det_cols: int = 512
    u_offset_px: float = 0.0  # Piercing-point horizontal offset from detector center (px)
    v_offset_px: float = 0.0  # Piercing-point vertical offset from detector center (px)
    in_plane_skew_rad: float = 0.0  # Detector in-plane rotation eta (rad)
    out_of_plane_tilt_rad: float = 0.0  # Detector tilt about horizontal axis (rad)

    @property
    def u0_px(self) -> float:
        return 0.5 * (self.det_cols - 1) + self.u_offset_px

    @property
    def v0_px(self) -> float:
        return 0.5 * (self.det_rows - 1) + self.v_offset_px


def _rotation_z(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def project_points(
    points_xyz: np.ndarray,
    gantry_angle_rad: float,
    geom: ConeBeamGeometry,
) -> np.ndarray:
    """Project 3D world coordinates (N, 3) onto 2D detector pixel coordinates (N, 2) [u, v].

    World frame:
      - Rotation axis is +Z.
      - At gantry_angle_rad == 0, X-ray source lies at (-sod, 0, 0) and principal ray points +X.
    """
    pts = np.atleast_2d(np.asarray(points_xyz, dtype=float))
    if pts.shape[1] != 3:
        raise ValueError(f"Expected points_xyz with shape (N, 3), got {pts.shape}")

    # Rotate object by +gantry_angle_rad (turntable convention)
    rot_pts = pts @ _rotation_z(gantry_angle_rad).T

    source = np.array([-geom.sod, 0.0, 0.0])
    det_center = np.array([geom.sdd - geom.sod, 0.0, 0.0])

    # Base detector unit vectors: u along +Y, v along +Z, normal along +X
    cos_t, sin_t = np.cos(geom.out_of_plane_tilt_rad), np.sin(geom.out_of_plane_tilt_rad)
    cos_e, sin_e = np.cos(geom.in_plane_skew_rad), np.sin(geom.in_plane_skew_rad)

    # Apply out-of-plane tilt around Y, then in-plane skew around detector normal
    normal_tilted = np.array([cos_t, 0.0, -sin_t])
    u_base = np.array([0.0, 1.0, 0.0])
    v_tilted = np.array([sin_t, 0.0, cos_t])

    u_axis = cos_e * u_base - sin_e * v_tilted
    v_axis = sin_e * u_base + cos_e * v_tilted

    rays = rot_pts - source  # (N, 3)
    denom = rays @ normal_tilted
    if np.any(np.abs(denom) < 1e-9):
        raise ValueError("Ray parallel to detector plane encountered during projection.")

    scale = ((det_center - source) @ normal_tilted) / denom
    hit_pts = source + scale[:, None] * rays
    rel = hit_pts - det_center

    u_mm = rel @ u_axis
    v_mm = rel @ v_axis

    u_px = geom.u0_px + u_mm / geom.pixel_pitch_u
    v_px = geom.v0_px + v_mm / geom.pixel_pitch_v
    return np.column_stack([u_px, v_px])


def simulate_bead_image(
    bead_centers_xyz: np.ndarray,
    gantry_angle_rad: float,
    geom: ConeBeamGeometry,
    sigma_px: float = 1.8,
    amplitude: float = 1000.0,
) -> np.ndarray:
    """Render a synthetic 2D attenuation projection image of Gaussian calibration beads."""
    uv = project_points(bead_centers_xyz, gantry_angle_rad, geom)
    uu, vv = np.meshgrid(
        np.arange(geom.det_cols, dtype=float),
        np.arange(geom.det_rows, dtype=float),
    )
    img = np.zeros((geom.det_rows, geom.det_cols), dtype=float)
    inv_two_var = 1.0 / (2.0 * sigma_px**2)
    for u_c, v_c in uv:
        dist_sq = (uu - u_c) ** 2 + (vv - v_c) ** 2
        img += amplitude * np.exp(-dist_sq * inv_two_var)
    return img
