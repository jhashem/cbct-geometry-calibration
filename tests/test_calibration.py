import numpy as np
from cbct_calibration import (
    ConeBeamGeometry,
    calibrate_geometry,
    project_points,
    simulate_bead_image,
    track_beads_across_orbit,
)


def test_centroid_recovers_projected_beads():
    geom = ConeBeamGeometry(
        sdd=800.0,
        sod=400.0,
        pixel_pitch_u=0.5,
        pixel_pitch_v=0.5,
        det_rows=128,
        det_cols=128,
        u_offset_px=2.5,
        v_offset_px=-1.25,
        in_plane_skew_rad=np.deg2rad(1.2),
    )
    beads = np.array([[10.0, 0.0, -12.0], [-8.0, 5.0, 12.0]])
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)

    stack = np.stack([simulate_bead_image(beads, a, geom) for a in angles], axis=0)
    b1_uv, b2_uv = track_beads_across_orbit(stack, threshold=50.0, split_vertical=True)

    for k, ang in enumerate(angles):
        expected = project_points(beads, ang, geom)
        np.testing.assert_allclose(b1_uv[k], expected[0], atol=1e-2)
        np.testing.assert_allclose(b2_uv[k], expected[1], atol=1e-2)


def test_nonlinear_calibration_recovers_geometry():
    true_geom = ConeBeamGeometry(
        sdd=1000.0,
        sod=500.0,
        pixel_pitch_u=0.25,
        pixel_pitch_v=0.25,
        det_rows=256,
        det_cols=256,
        u_offset_px=4.2,
        v_offset_px=-3.1,
        in_plane_skew_rad=np.deg2rad(1.75),
    )
    beads = np.array(
        [
            [15.0, 0.0, -18.0],
            [-12.0, 10.0, 18.0],
            [5.0, -14.0, 4.0],
        ]
    )
    angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    observed = np.stack([project_points(beads, a, true_geom) for a in angles], axis=0)

    nominal_guess = ConeBeamGeometry(
        sdd=985.0,
        sod=510.0,
        pixel_pitch_u=0.25,
        pixel_pitch_v=0.25,
        det_rows=256,
        det_cols=256,
        u_offset_px=0.0,
        v_offset_px=0.0,
        in_plane_skew_rad=0.0,
    )
    est = calibrate_geometry(observed, beads, angles, nominal_guess)

    assert np.isclose(est.sdd, true_geom.sdd, atol=1e-3)
    assert np.isclose(est.sod, true_geom.sod, atol=1e-3)
    assert np.isclose(est.u_offset_px, true_geom.u_offset_px, atol=1e-3)
    assert np.isclose(est.v_offset_px, true_geom.v_offset_px, atol=1e-3)
    assert np.isclose(est.in_plane_skew_rad, true_geom.in_plane_skew_rad, atol=1e-5)
