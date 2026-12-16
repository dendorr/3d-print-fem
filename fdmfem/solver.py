"""Linear static analysis of a sliced part under a distributed surface force."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .failure import tsai_wu_lambda
from .fem import VoxelFEM, bond, frames_from_tangent
from .materials import infill_C_and_strength


@dataclass(frozen=True)
class Result:
    safety_factor: float
    displacement_mm: float
    critical_point_mm: tuple[float, float, float]
    phase: str


def _boundary_conditions(fem, vm, fixed_box, load_box, force_n):
    force = np.asarray(force_n, dtype=float)
    if force.shape != (3,) or not np.isfinite(force).all() or not np.any(force):
        raise ValueError("Force must be a nonzero vector of three finite values in newtons")
    faces = fem.surface_faces(vm.mask)
    centers = vm.to_cad(fem.node_xyz[faces].mean(axis=1))

    def select(box, name):
        bounds = np.asarray(box, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
            raise ValueError(f"{name} box needs two ordered XYZ corners in mm")
        inside = np.all((centers >= bounds[0]) & (centers <= bounds[1]), axis=1)
        if not inside.any():
            raise ValueError(f"{name} box misses all exposed face centers at this voxel size")
        return faces[inside].ravel()

    fixed = np.unique(select(fixed_box, "Fixed"))
    loaded = select(load_box, "Load")
    if np.intersect1d(fixed, loaded).size:
        raise ValueError("Fixed and loaded surfaces share nodes. Separate the boxes or refine the mesh")
    # Each equal-area face contributes one quarter of its force to each corner.
    weights = np.bincount(loaded, minlength=fem.n_nodes) / loaded.size
    return fixed, weights[:, None] * (vm.R @ force)


def solve(sm, settings, material, fixed_box, load_box, force_n):
    """Boxes contain exposed face centers. All inputs and output positions use CAD axes."""
    vm = sm.vm
    if ndimage.label(vm.mask)[1] != 1:
        raise ValueError("The voxel mesh must contain one face-connected solid")
    fem = VoxelFEM(sm.idx, vm.h, vm.origin)
    fixed, loads = _boundary_conditions(fem, vm, fixed_box, load_box, force_n)

    bead = material.bead_stiffness()
    strengths = material.bead_strengths()
    wall = bond(frames_from_tangent(sm.tdir))
    angles = np.radians([settings.infill_direction, settings.infill_direction + 90])
    shells = bond(frames_from_tangent(np.column_stack((np.cos(angles), np.sin(angles), np.zeros(2)))))

    stiffness = (wall @ bead @ wall.transpose(0, 2, 1)) * sm.f_wall[:, None, None]
    for transform in shells:
        stiffness += (transform @ bead @ transform.T) * (0.5 * sm.f_shell[:, None, None])
    infill = sm.f_inf > 1e-12
    if infill.any():
        density = settings.sparse_infill_density
        if not 0 < density <= 1:
            raise ValueError("Homogenized infill requires a density above 0% and at most 100%")
        core, core_limits = infill_C_and_strength(material, density, settings.sparse_infill_pattern, 1., 1.)
        stiffness += core * sm.f_inf[:, None, None]

    u = fem.displacements(stiffness, fixed, loads)
    strain = fem.strains(u.ravel())
    best = np.inf
    critical = None

    def check(phase, mask, stress, limits):
        nonlocal best, critical
        factors = tsai_wu_lambda(stress, limits)
        if np.isnan(factors).any():
            raise RuntimeError("Invalid stress or failure multiplier")
        if factors.size and factors.min() < best:
            best = float(factors.min())
            critical = (phase, np.flatnonzero(mask)[factors.argmin()])

    walls = sm.f_wall > 1e-12
    local = np.einsum("nji,nj->ni", wall[walls], strain[walls])
    check("wall", walls, local @ bead.T, strengths)
    skin = sm.f_shell > 1e-12
    for transform in shells:
        check("shell", skin, strain[skin] @ transform @ bead.T, strengths)
    if infill.any():
        check("infill", infill, strain[infill] @ core.T, core_limits)
    if critical is None:
        raise RuntimeError("No finite failure multiplier found. Refine the mesh and check the load")
    phase, index = critical
    point = vm.to_cad(vm.centers_build(sm.idx[index]))
    return Result(best, float(np.linalg.norm(u, axis=1).max()), tuple(map(float, point)), phase)
