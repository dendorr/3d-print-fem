"""Tsai-Wu load multiplier for stresses in local material axes."""

import numpy as np


def tsai_wu_lambda(stress, strengths):
    """Normal tension/compression limits in X,Y,Z, then shear limits in YZ,XZ,XY."""
    limits = np.asarray(strengths, dtype=float)
    if limits.shape != (9,) or np.any(limits <= 0) or not np.isfinite(limits).all():
        raise ValueError("Nine positive material strengths are required")
    tension, compression = limits[:6:2], limits[1:6:2]
    normal = stress[:, :3] / np.sqrt(tension * compression)
    shear = stress[:, 3:] / limits[6:]
    # Pairwise differences implement the -0.5 normalized Tsai-Wu interaction terms.
    a = 0.5 * np.sum((normal - np.roll(normal, 1, axis=1))**2, axis=1)
    a += np.sum(shear**2, axis=1)
    b = stress[:, :3] @ (1 / tension - 1 / compression)
    root = np.sqrt(b**2 + 4 * a)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, 2 / (root + b), np.where(a > 0, (root - b) / (2 * a), np.inf))
