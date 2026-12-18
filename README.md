# cbct-geometry-calibration

Python toolkit for cone-beam computed tomography (CBCT) detector geometry modeling, synthetic calibration phantom forward projection, sub-pixel bead centroid tracking, and geometric misalignment estimation.

## Features
- Forward Projection (geometry.py): Pinhole cone-beam X-ray source/detector projection supporting principal-point offsets, detector in-plane skew, and out-of-plane tilt.
- Bead Centroid Extraction (centroids.py): Thresholded sub-pixel intensity-weighted centroid localization and multi-view orbit tracking.
- Geometric Calibration (solver.py): Levenberg-Marquardt nonlinear least-squares solver recovering SDD, SOD, detector offsets, and skew from multi-angle bead trajectories.

## Quickstart
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e . pytest
    pytest

## Roadmap
- Analytic two-bead ellipse-fitting initializer (closed-form seed before nonlinear refinement)
- Helical trajectory forward projection and z-pitch calibration
- Out-of-plane tilt and roll joint observability diagnostics
- CLI interface for loading .npy and TIFF projection stacks
