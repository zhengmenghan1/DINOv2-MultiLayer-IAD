"""Frozen convex fusion of baseline and normal-statistics pixel predictions."""
from __future__ import annotations
import numpy as np


def blend_pixel_maps(baseline, candidate, weight):
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("pixel fusion weight must be finite and in [0,1]")
    baseline = np.asarray(baseline, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    if baseline.ndim != 2 or baseline.shape != candidate.shape:
        raise ValueError("pixel fusion requires matching two-dimensional maps")
    if not np.isfinite(baseline).all() or not np.isfinite(candidate).all():
        raise ValueError("pixel fusion input contains nonfinite values")
    if weight == 0:
        return baseline.copy()
    if weight == 1:
        return candidate.copy()
    return (1 - weight) * baseline + weight * candidate
