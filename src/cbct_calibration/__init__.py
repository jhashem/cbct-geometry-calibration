"""Cone-beam CT geometric simulation and bead-phantom calibration toolkit."""

from .geometry import ConeBeamGeometry, project_points, simulate_bead_image
from .centroids import find_weighted_centroid, track_beads_across_orbit
from .solver import calibrate_geometry

__all__ = [
    "ConeBeamGeometry",
    "project_points",
    "simulate_bead_image",
    "find_weighted_centroid",
    "track_beads_across_orbit",
    "calibrate_geometry",
]
