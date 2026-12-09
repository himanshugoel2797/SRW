"""Basic beam/spot metrics for SRW intensity or projected wavefront data.

Standalone (numpy only). Physical sizes use the mesh step when a mesh dict is
provided; otherwise sizes are in pixels.
"""

from __future__ import annotations

import numpy as np


def _steps(mesh: dict | None):
    if not mesh:
        return 1.0, 1.0
    nx = max(int(mesh.get("nx", 1)), 1)
    ny = max(int(mesh.get("ny", 1)), 1)
    dx = (mesh.get("xFin", 0.0) - mesh.get("xStart", 0.0)) / max(nx - 1, 1)
    dy = (mesh.get("yFin", 0.0) - mesh.get("yStart", 0.0)) / max(ny - 1, 1)
    return abs(dx) or 1.0, abs(dy) or 1.0


def _fwhm_samples(profile: np.ndarray) -> float | None:
    p = np.asarray(profile, dtype=float)
    m = float(p.max()) if p.size else 0.0
    if m <= 0:
        return None
    idx = np.where(p >= m / 2.0)[0]
    if idx.size < 2:
        return None
    return float(idx[-1] - idx[0] + 1)


def stats(data2d, mesh: dict | None = None) -> dict:
    """Return spot metrics: total, peak, centroid, RMS size, FWHM."""
    a = np.asarray(data2d, dtype=float)
    finite = np.isfinite(a)
    if not finite.any():
        return {"error": "no finite data"}
    av = np.where(finite, a, 0.0)
    total = float(av.sum())
    peak = float(av.max())
    dx, dy = _steps(mesh)

    ys, xs = np.indices(a.shape)
    if total > 0:
        cx = float((av * xs).sum() / total)
        cy = float((av * ys).sum() / total)
        var_x = float((av * (xs - cx) ** 2).sum() / total)
        var_y = float((av * (ys - cy) ** 2).sum() / total)
    else:
        cx = cy = float("nan")
        var_x = var_y = float("nan")

    hcut = av[a.shape[0] // 2, :]
    vcut = av[:, a.shape[1] // 2]
    fwhm_x = _fwhm_samples(hcut)
    fwhm_y = _fwhm_samples(vcut)

    return {
        "shape": list(a.shape),
        "total": total,
        "peak": peak,
        "centroid_x": cx * dx,
        "centroid_y": cy * dy,
        "rms_x": (var_x ** 0.5) * dx,
        "rms_y": (var_y ** 0.5) * dy,
        "fwhm_x": None if fwhm_x is None else fwhm_x * dx,
        "fwhm_y": None if fwhm_y is None else fwhm_y * dy,
        "units": "m" if mesh else "pixel",
        "note": "sizes in mesh units when a mesh is supplied; else pixels",
    }
