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
    faces, axes = fem.surface_faces(vm.mask)
    centers = vm.to_cad(fem.node_xyz[faces].mean(axis=1))

    def select(box, name):
        bounds = np.asarray(box, dtype=float)
        if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
            raise ValueError(f"{name} box needs two ordered XYZ corners in mm")
        inside = np.all((centers >= bounds[0]) & (centers <= bounds[1]), axis=1)
        if not inside.any():
            raise ValueError(f"{name} box misses all exposed face centers at this voxel size")
        return inside

    fixed = np.unique(faces[select(fixed_box, "Fixed")])
    loaded = select(load_box, "Load")
    if np.intersect1d(fixed, faces[loaded]).size:
        raise ValueError("Fixed and loaded surfaces share nodes. Separate the boxes or refine the mesh")
    # Uniform traction integrates to one quarter of the face force at each corner.
    area = np.prod(vm.spacing) / vm.spacing[axes[loaded]]
    weights = np.bincount(faces[loaded].ravel(), weights=np.repeat(area, 4), minlength=fem.n_nodes)
    weights /= 4 * area.sum()
    return fixed, weights[:, None] * (vm.R @ force)


def _field(vm, idx, safety, displacement, stress):
    """Cell-center build-frame fields in mm and MPa. Stresses are phase averages."""
    normal = stress[:, :3]
    von_mises = np.sqrt(0.5 * np.sum((normal - np.roll(normal, 1, axis=1))**2, axis=1)
                        + 3 * np.sum(stress[:, 3:]**2, axis=1))
    shear_z = np.hypot(stress[:, 3], stress[:, 4])
    # Zero stress gives an unbounded load multiplier. JSON has no infinity.
    safety = np.minimum(safety, np.finfo(float).max)
    values = np.column_stack((safety, displacement, von_mises, normal[:, 2], shear_z))
    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite stress or displacement field")
    start = idx.min(axis=0)
    return dict(origin=(vm.origin + start * vm.spacing).tolist(), spacing=vm.spacing.tolist(),
                cells=[ijk + row for ijk, row in zip((idx - start).tolist(), values.tolist())])


def solve(sm, settings, material, fixed_box, load_box, force_n, *, with_field=False):
    """Use CAD axes for boxes, forces and critical point. Optional fields use build axes."""
    vm = sm.vm
    if ndimage.label(vm.mask)[1] != 1:
        raise ValueError("The voxel mesh must contain one face-connected solid")
    fem = VoxelFEM(sm.idx, vm.spacing, vm.origin)
    fixed, loads = _boundary_conditions(fem, vm, fixed_box, load_box, force_n)

    bead = material.bead_stiffness()
    strengths = material.bead_strengths()
    wall = bond(frames_from_tangent(sm.tdir))
    angles = np.radians([settings.infill_direction, settings.infill_direction + 90])
    shells = bond(frames_from_tangent(np.column_stack((np.cos(angles), np.sin(angles), np.zeros(2)))))

    stiffness = (wall @ bead @ wall.transpose(0, 2, 1)) * sm.f_wall[:, None, None]
    # Nominal layer planes alternate solid raster axes. Coarser cells average both.
    skin = sm.f_shell > 1e-12
    if vm.layer_mm is None:
        skins = [(skin, 0.5), (skin, 0.5)]
    else:
        parity = (sm.idx[:, 2] - sm.idx[:, 2].min()) % 2
        skins = [(skin & (parity == i), 1.) for i in range(2)]
    for transform, (mask, weight) in zip(shells, skins):
        stiffness[mask] += (transform @ bead @ transform.T) * (weight * sm.f_shell[mask, None, None])
    infill = sm.f_inf > 1e-12
    if infill.any():
        density = settings.sparse_infill_density
        if not 0 < density <= 1:
            raise ValueError("Homogenized infill requires a density above 0% and at most 100%")
        core, core_limits = infill_C_and_strength(material, density, settings.sparse_infill_pattern, 1., 1.)
        stiffness += core * sm.f_inf[:, None, None]

    u = fem.displacements(stiffness, fixed, loads)
    strain = fem.strains(u.ravel())
    safety = np.full(len(strain), np.inf) if with_field else None
    best = np.inf
    critical = None

    def check(phase, mask, stress, limits):
        nonlocal best, critical
        factors = tsai_wu_lambda(stress, limits)
        if np.isnan(factors).any():
            raise RuntimeError("Invalid stress or failure multiplier")
        if with_field:
            safety[mask] = np.minimum(safety[mask], factors)
        if factors.size and factors.min() < best:
            best = float(factors.min())
            critical = (phase, np.flatnonzero(mask)[factors.argmin()])

    walls = sm.f_wall > 1e-12
    local = np.einsum("nji,nj->ni", wall[walls], strain[walls])
    check("wall", walls, local @ bead.T, strengths)
    for transform, (mask, _) in zip(shells, skins):
        check("shell", mask, strain[mask] @ transform @ bead.T, strengths)
    if infill.any():
        check("infill", infill, strain[infill] @ core.T, core_limits)
    if critical is None:
        raise RuntimeError("No finite failure multiplier found. Refine the mesh and check the load")
    phase, index = critical
    point = vm.to_cad(vm.centers_build(sm.idx[index]))
    result = Result(best, float(np.linalg.norm(u, axis=1).max()), tuple(map(float, point)), phase)

    if not with_field:
        return result
    stress = np.einsum("nij,nj->ni", stiffness, strain)
    return result, _field(vm, sm.idx, safety, u[fem.enodes].mean(axis=1), stress)
