"""Linear static analysis of a sliced part under a distributed surface force."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .failure import (CRITICAL_MM, INFILL_MODE, MODES, average, fracture_normal, tsai_wu)
from .fem import VoxelFEM, bond, frames_from_tangent
from .materials import infill_C_and_strength


@dataclass(frozen=True)
class Result:
    safety_factor: float
    displacement_mm: float
    critical_point_mm: tuple[float, float, float]
    phase: str
    mode: str
    crack_normal: tuple[float, float, float]   # CAD axes
    interlayer_safety_factor: float


PHASES = ("wall", "shell", "infill")
_LAYER = np.array([0., 0., 1., 1., 1., 0.])    # stresses that pull layers apart: 33, 23, 13
_UNLOADED = 1e6                                # JSON has no infinity


def converged(results):
    """Judge two mesh sizes (Result objects or safety factors): the lower value, the gap, trust."""
    values = [float(getattr(r, "safety_factor", r)) for r in results]
    if len(values) < 2:
        raise ValueError("Convergence needs results from two mesh sizes")
    low = min(values)
    spread = 100 * (max(values) - low) / max(low, 1e-12)
    return dict(estimate=low, spread_pct=spread, reliable=spread <= 10)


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


def _field(vm, idx, safety, displacement, stress, *extra):
    """Cell-center build-frame fields in mm and MPa. Stresses are phase averages of the load alone."""
    normal = stress[:, :3]
    von_mises = np.sqrt(0.5 * np.sum((normal - np.roll(normal, 1, axis=1))**2, axis=1)
                        + 3 * np.sum(stress[:, 3:]**2, axis=1))
    shear_z = np.hypot(stress[:, 3], stress[:, 4])
    # Zero stress gives an unbounded load multiplier. JSON has no infinity.
    safety = np.minimum(safety, np.finfo(float).max)
    values = np.column_stack((safety, displacement, von_mises, normal[:, 2], shear_z, *extra))
    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite stress or displacement field")
    start = idx.min(axis=0)
    return dict(origin=(vm.origin + start * vm.spacing).tolist(), spacing=vm.spacing.tolist(),
                cells=[ijk + row for ijk, row in zip((idx - start).tolist(), values.tolist())])


def solve(sm, settings, material, fixed_box, load_box, force_n, *, with_field=False):
    """Use CAD axes for boxes, forces, critical point and crack normal. Optional fields use build axes.

    Failure index 1/lambda is the worst of 3D Tsai-Wu and the same criterion on the interlayer
    stresses alone (in-plane tension must not hide delamination). It is averaged over CRITICAL_MM,
    phase by phase; cells touching a support or the loaded patch take no part. Residual tension is a fixed prestress.
    """
    vm = sm.vm
    if ndimage.label(vm.mask)[1] != 1:
        raise ValueError("The voxel mesh must contain one face-connected solid")
    fem = VoxelFEM(sm.idx, vm.spacing, vm.origin)
    fixed, loads = _boundary_conditions(fem, vm, fixed_box, load_box, force_n)
    n = len(sm.idx)

    def per_cell(name, default):
        value = getattr(sm, name, None)
        return np.full(n, default) if value is None else np.asarray(value, float)

    weld = np.maximum(per_cell("bond", 1.), 1e-3)
    prestress = np.zeros((n, 6))
    prestress[:, 2] = per_cell("residual_mpa", 0.)

    bead = material.bead_stiffness()
    strengths = np.tile(material.bead_strengths(), (n, 1))
    strengths[:, 4] = np.minimum(material.sigma_z * weld, 0.95 * strengths[:, 0])
    strengths[:, 6:8] = material.k_Sint * strengths[:, 4:5]
    wall = bond(frames_from_tangent(sm.tdir))
    angles = np.radians([settings.infill_direction, settings.infill_direction + 90])
    rasters = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(2)))
    shells = bond(frames_from_tangent(rasters))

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
    core = np.zeros((n, 6, 6))
    core_limits = np.ones((n, 9))
    if infill.any():
        density = getattr(sm, "rho_inf", None)
        if density is None:
            density = settings.sparse_infill_density
            if not 0 < density <= 1:
                raise ValueError("Homogenized infill requires a density above 0% and at most 100%")
            density = np.full(n, density)
        else:
            density = np.clip(np.round(np.asarray(density) * 20) / 20, 0.05, 1.)
        for rho in np.unique(density[infill]):
            m = infill & (density == rho)
            core[m], core_limits[m] = infill_C_and_strength(
                material, rho, settings.sparse_infill_pattern, 1., 1.)
        core_limits[:, [4, 6, 7]] *= weld[:, None]
        stiffness[infill] += core[infill] * sm.f_inf[infill, None, None]

    u = fem.displacements(stiffness, fixed, loads)
    strain = fem.strains(u.ravel())
    # Rows are the phases. Slivers below 2% of a cell are voxelization noise, not printed material.
    fraction = np.vstack((sm.f_wall, sm.f_shell, sm.f_inf))
    fraction = np.where(fraction > 0.02, fraction, 0.)
    index, layer_index = np.zeros((3, n)), np.zeros((3, n))
    mode, road = np.zeros((3, n), int), np.zeros((3, n, 3))

    def check(pid, mask, stress, limits, direction):
        cells = np.flatnonzero(mask)
        lam, md = tsai_wu(stress, limits, prestress[cells])
        lam_z, md_z = tsai_wu(stress * _LAYER, limits, prestress[cells])
        md = np.where(lam_z < lam, md_z, md)
        lam = np.minimum(lam, lam_z)
        if np.isnan(lam).any():
            raise RuntimeError("Invalid stress or failure multiplier")
        layer_index[pid, cells] = np.maximum(layer_index[pid, cells], 1 / np.maximum(lam_z, 1e-3))
        fi = 1 / np.maximum(lam, 1e-3)
        worse = fi > index[pid, cells]
        hit = cells[worse]
        index[pid, hit] = fi[worse]
        mode[pid, hit] = (INFILL_MODE[md] if pid == 2 else md)[worse]
        road[pid, hit] = direction[hit] if direction.ndim == 2 else direction

    walls = fraction[0] > 0
    check(0, walls, np.einsum("nji,nj->ni", wall[walls], strain[walls]) @ bead.T, strengths[walls], sm.tdir)
    for transform, raster, (mask, _) in zip(shells, rasters, skins):
        m = mask & (fraction[1] > 0)
        check(1, m, strain[m] @ transform @ bead.T, strengths[m], raster)
    m = fraction[2] > 0
    check(2, m, np.einsum("nij,nj->ni", core[m], strain[m]), core_limits[m], np.zeros(3))

    # The idealised clamp and load patch concentrate stress no real support has.
    held = np.concatenate((fixed, np.flatnonzero(np.any(loads != 0, axis=1))))
    valid = ~np.isin(fem.enodes, held).any(axis=1)
    if not valid.any():
        valid[:] = True
    # Each material is averaged over its own volume, so a wall never dilutes the infill behind it.
    def spread(values):
        rows = [average(vm, sm.idx, values[p], CRITICAL_MM, valid * fraction[p]) for p in range(3)]
        return np.where(fraction > 0, rows, 0.)

    by_phase = spread(index)
    phase, smooth = by_phase.argmax(axis=0), by_phase.max(axis=0)
    smooth_z = spread(layer_index).max(axis=0)
    j = np.flatnonzero(valid)[smooth[valid].argmax()]
    if smooth[j] <= 0:
        raise RuntimeError("No finite failure multiplier found. Refine the mesh and check the load")
    best, p = float(1 / smooth[j]), phase[j]
    # Name the mode from the worst raw cell inside the averaging window of the critical point.
    centres = vm.centers_build(sm.idx)
    near = np.flatnonzero(valid & (fraction[p] > 0) & (np.linalg.norm(centres - centres[j], axis=1)
                                                      <= max(CRITICAL_MM, 1.5 * vm.spacing.max())))
    k = near[index[p, near].argmax()]
    normal = vm.to_cad(fracture_normal(mode[p, k], stiffness[k] @ strain[k], road[p, k]))
    result = Result(best, float(np.linalg.norm(u, axis=1).max()),
                    tuple(map(float, vm.to_cad(centres[j]))), PHASES[p], MODES[int(mode[p, k])],
                    tuple(map(float, normal)),
                    float(1 / max(smooth_z[valid].max(), 1 / _UNLOADED)))

    if not with_field:
        return result
    with np.errstate(divide="ignore"):
        # Excluded cells must not paint a value at or below the reported minimum.
        safety = np.where(valid, 1 / smooth, np.maximum(1 / smooth, np.nextafter(best, np.inf)))
        interlayer = np.clip(1 / smooth_z, result.interlayer_safety_factor, _UNLOADED)
    stress = np.einsum("nij,nj->ni", stiffness, strain)
    return result, _field(vm, sm.idx, safety, u[fem.enodes].mean(axis=1), stress,
                          interlayer, weld, phase, mode[phase, np.arange(n)])
