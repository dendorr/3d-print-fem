"""3D Tsai-Wu in bead axes: load multiplier, failure mode, crack plane, critical-distance average."""

from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.special import erf

from .fem import NODE_OFFS

MODES = {
    0: "road break",
    1: "separation of neighbouring roads",
    2: "delamination",
    3: "interlayer shear",
    4: "in-plane shear",
    5: "crushing",
    6: "infill crushing or tearing",
    7: "infill delamination",
    8: "infill shear",
    9: "infill interlayer shear",
}
INTERLAYER = (2, 3, 7, 9)
INFILL_MODE = np.array([6, 6, 7, 9, 8, 6])          # solid mode id -> infill mode id
_COMPONENT_MODE = np.array([0, 1, 2, 3, 3, 4])      # dominant of 11,22,33,23,13,12

# Averaging length in mm (Taylor, Theory of Critical Distances). Estimate, not measured on printed PETG.
CRITICAL_MM = 0.8


def is_interlayer(mode):
    return np.isin(mode, INTERLAYER)


def tsai_wu(stress, strengths, prestress=None):
    """Load multiplier lam with F(lam*stress + prestress) = 1, and the dominant mode there.

    stress (n,6) in bead axes; strengths [Xt,Xc,Yt,Yc,Zt,Zc,S23,S13,S12], (9,) or (n,9).
    prestress (6,) or (n,6) does not scale with the load. lam = 0: the prestress alone breaks.
    """
    stress = np.asarray(stress, float)
    limits = np.asarray(strengths, float)
    if limits.shape not in ((9,), (len(stress), 9)) or not np.all((limits > 0) & np.isfinite(limits)):
        raise ValueError("Nine positive material strengths are required")
    limits = np.broadcast_to(limits, (len(stress), 9))
    pre = np.broadcast_to(0. if prestress is None else np.asarray(prestress, float), stress.shape)
    tension, compression = limits[:, :6:2], limits[:, 1:6:2]
    scale = np.sqrt(tension * compression)
    linear = 1 / tension - 1 / compression

    def quadratic(s):
        # Pairwise differences implement the -0.5 normalized Tsai-Wu interaction terms.
        n = s[:, :3] / scale
        return 0.5 * np.sum((n - np.roll(n, 1, axis=1))**2, axis=1) + np.sum((s[:, 3:] / limits[:, 6:])**2, axis=1)

    n, m = stress[:, :3] / scale, pre[:, :3] / scale
    cross = (2 * np.sum(n * m, axis=1) - np.sum(n * (np.roll(m, 1, axis=1) + np.roll(m, -1, axis=1)), axis=1)
             + 2 * np.sum(stress[:, 3:] * pre[:, 3:] / limits[:, 6:]**2, axis=1))
    a = quadratic(stress)
    b = np.sum(stress[:, :3] * linear, axis=1) + cross
    c = np.sum(pre[:, :3] * linear, axis=1) + quadratic(pre) - 1
    root = np.sqrt(np.maximum(b * b - 4 * a * c, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(b > 0, -2 * c / (root + b), np.where(a > 0, (root - b) / (2 * a), np.inf))
    lam = np.where(c < 0, lam, 0.)

    failing = pre + np.where(np.isfinite(lam), lam, 1.)[:, None] * stress
    limit = np.column_stack((np.where(failing[:, :3] >= 0, tension, compression), limits[:, 6:]))
    k = np.argmax(np.abs(failing) / limit, axis=1)
    crushed = (k < 3) & (failing[np.arange(len(k)), k] < 0)
    return lam, np.where(crushed, 5, _COMPONENT_MODE[k])


def average(vm, idx, values, length_mm, valid=None):
    """Critical-distance average: Gaussian of sigma = length_mm/2 over solid voxels only.

    Weights are the Gaussian integrated over each cell, so the window keeps its size in mm on any
    grid. `valid` is a bool mask or a weight per voxel (e.g. the fraction of one material in it);
    voxels of zero weight receive their weighted neighbours' average.
    """
    values = np.asarray(values, float)
    use = np.ones(len(values)) if valid is None else np.asarray(valid, float)
    cells = tuple(idx.T)
    total, weight = np.zeros(vm.mask.shape), np.zeros(vm.mask.shape)
    total[cells] = values * use
    weight[cells] = use
    sigma = 0.5 * length_mm
    for axis, step in enumerate(vm.spacing):
        r = int(np.ceil(2.5 * sigma / step))
        w = np.diff(erf((np.arange(-r, r + 2) - 0.5) * step / (sigma * np.sqrt(2)))) / 2
        total = ndimage.correlate1d(total, w, axis, mode="constant")
        weight = ndimage.correlate1d(weight, w, axis, mode="constant")
    total, weight = total[cells], weight[cells]
    return np.where(weight > 1e-6, total / np.maximum(weight, 1e-6), values)


def corner_average(vm, idx, values, length_mm, valid):
    """average() of corner values (8,n), corners in NODE_OFFS order, on a grid of half cells: cell maxima (n,).

    Each half cell takes the value at its outer corner, so a bending peak at the surface is kept and the
    result barely depends on the cell size (it errs on the safe side on coarse cells).
    """
    half = SimpleNamespace(mask=np.zeros(np.multiply(vm.mask.shape, 2), bool), spacing=vm.spacing / 2)
    sub = (2 * idx[None] + NODE_OFFS[:, None]).reshape(-1, 3)
    out = average(half, sub, values.ravel(), length_mm, np.tile(valid, 8))
    return out.reshape(8, -1).max(axis=0)


def principal_stress(voigt):
    """Principal stresses (ascending) and directions (columns) of one Voigt stress (6,)."""
    s = np.asarray(voigt, float)
    return np.linalg.eigh(np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]]))


def fracture_normal(mode, stress, road):
    """Build-frame normal of the plane the crack opens on.

    Interlayer modes: the layer plane. Road break: the road direction. Otherwise the largest
    principal stress direction within the layer.
    """
    if is_interlayer(mode):
        return np.array([0., 0., 1.])
    if mode == 0 and np.linalg.norm(road[:2]) > 0.5:
        n = np.array([road[0], road[1], 0.])
    else:
        in_plane = np.asarray(stress, float) * [1, 1, 0, 0, 0, 1]
        _, v = principal_stress(in_plane)
        # The zero Z eigenvalue can sort last under biaxial compression: take in-plane vectors only.
        flat = v[:, np.abs(v[2]) < 0.5]
        n = np.array([flat[0, -1], flat[1, -1], 0.])
    return n / np.linalg.norm(n)
