"""Linear static and fatigue analysis of a sliced part: load cases on clamped faces, screws and a table.

Public entry points: study(), and solve() for one face load on one clamped box.
Boxes, forces, critical points and crack normals are CAD coordinates; fields are build coordinates.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import fasteners, fatigue, loads as load_shapes, submodel
from .failure import CRITICAL_MM, INFILL_MODE, MODES, corner_average, fracture_normal, tsai_wu
from .fasteners import Support
from .fem import VoxelFEM, bond, build_constraints, frames_from_tangent
from .holes import Hole
from .materials import infill_C_and_strength

PHASES = ("wall", "shell", "infill")
COLUMNS = ["i", "j", "k", "safety", "ux", "uy", "uz", "von_mises", "normal_z", "shear_z",
           "interlayer", "bond", "phase", "mode"]
_LAYER = np.array([0., 0., 1., 1., 1., 0.])    # stresses that pull layers apart: 33, 23, 13
# How far a face traction on sparse infill is not the structure: Saint-Venant, the face's smaller side,
# kept within these limits (estimate).
PATCH_MM = (4 * CRITICAL_MM, 8.0)
_UNLOADED = 1e6                                # JSON has no infinity
_MAX_CYCLES = 1e12


@dataclass
class FaceLoad:
    box: list        # [[x,y,z],[x,y,z]] CAD mm: the exposed faces whose centre is inside
    force_n: tuple   # total force, CAD axes


@dataclass
class HoleLoad:
    hole: Hole
    force_n: tuple   # pin pressure on the wall, perpendicular to the hole axis


@dataclass
class TorqueLoad:
    box: list
    moment_nmm: float
    axis: tuple      # CAD


@dataclass
class Case:
    name: str
    loads: list                  # applied together
    cycles: float | None = None  # load cycles wanted: asks for the fatigue results
    R: float = 0.0               # min/max load ratio; below 0 the load also acts reversed (-1 fully)


@dataclass
class Supports:
    boxes: tuple = ()             # clamped boxes, CAD
    screws: tuple = ()            # fasteners.Screw
    table: Support | None = None  # fasteners.Support


@dataclass(frozen=True)
class CaseResult:
    name: str
    safety_factor: float               # load multiplier to static failure, over every direction the case takes
    interlayer_safety_factor: float
    displacement_mm: float
    critical_point_mm: tuple           # CAD
    phase: str
    mode: str
    crack_normal: tuple                # CAD
    cycles_to_failure: float | None    # None without cycles; capped at 1e12
    fatigue_scale: float | None        # load multiplier that still reaches Case.cycles; capped at 1e6


@dataclass
class Study:
    cases: list          # CaseResult, in the order given
    governing: int       # case with the lowest static safety factor
    field: dict | None   # origin, spacing, columns, cells (global grid, build frame)
    info: list
    warnings: list
    warm: dict           # pass back as warm= to start the next study of the same part and supports


@dataclass(frozen=True)
class Result:
    safety_factor: float
    displacement_mm: float
    critical_point_mm: tuple[float, float, float]
    phase: str
    mode: str
    crack_normal: tuple[float, float, float]   # CAD axes
    interlayer_safety_factor: float


def converged(results):
    """Judge two mesh sizes (Result objects or safety factors): the lower value, the gap, trust."""
    values = [float(getattr(r, "safety_factor", r)) for r in results]
    if len(values) < 2:
        raise ValueError("Convergence needs results from two mesh sizes")
    low = min(values)
    spread = 100 * (max(values) - low) / max(low, 1e-12)
    return dict(estimate=low, spread_pct=spread, reliable=spread <= 10)


class _Domain:
    """One voxel model (the part, or a refined box of it): stiffness and strength of every cell."""

    def __init__(self, sm, settings, material, fem, z0):
        vm = sm.vm
        self.vm, self.fem, self.idx = vm, fem, sm.idx
        self.centres = vm.centers_build(sm.idx)
        n = len(sm.idx)

        def per_cell(name, default):
            value = getattr(sm, name, None)
            return np.full(n, default) if value is None else np.asarray(value, float)

        self.weld = np.maximum(per_cell("bond", 1.), 1e-3)
        self.prestress = np.zeros((n, 6))
        self.prestress[:, 2] = per_cell("residual_mpa", 0.)
        if not (np.isfinite(self.weld).all() and np.isfinite(self.prestress).all()):
            raise ValueError("Bond factors and residual stresses must be finite")

        self.bead = material.bead_stiffness()
        strengths = np.tile(material.bead_strengths(), (n, 1))
        strengths[:, 4] = np.minimum(material.sigma_z * self.weld, 0.95 * strengths[:, 0])
        strengths[:, 6:8] = material.k_Sint * strengths[:, 4:5]
        self.strengths = strengths
        self.tdir = sm.tdir
        self.wall = bond(frames_from_tangent(sm.tdir))
        angles = np.radians([settings.infill_direction, settings.infill_direction + 90])
        self.rasters = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(2)))
        self.shells = bond(frames_from_tangent(self.rasters))

        stiffness = (self.wall @ self.bead @ self.wall.transpose(0, 2, 1)) * sm.f_wall[:, None, None]
        # Nominal layer planes alternate solid raster axes. Coarser cells average both.
        skin = sm.f_shell > 1e-12
        if vm.layer_mm is None:
            self.skins = [(skin, 0.5), (skin, 0.5)]
        else:
            # Counted from the bottom of the part, so a refined box keeps the raster of the whole.
            parity = np.floor((self.centres[:, 2] - z0) / vm.spacing[2]).astype(int) % 2
            self.skins = [(skin & (parity == i), 1.) for i in range(2)]
        for transform, (mask, weight) in zip(self.shells, self.skins):
            stiffness[mask] += (transform @ self.bead @ transform.T) * (weight * sm.f_shell[mask, None, None])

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
            core_limits[:, [4, 6, 7]] *= self.weld[:, None]
            stiffness[infill] += core[infill] * sm.f_inf[infill, None, None]
        self.stiffness, self.core, self.core_limits = stiffness, core, core_limits

        # Rows are the phases. Slivers below 2% of a cell are voxelization noise, not printed material.
        fraction = np.vstack((sm.f_wall, sm.f_shell, sm.f_inf))
        self.fraction = np.where(fraction > 0.02, fraction, 0.)

    def judge(self, u, valid, patch=None):
        """Failure index r = load / static failure load of every cell for one displacement solution.

        r is 1/lambda of the worst of 3D Tsai-Wu and the same criterion on the interlayer stresses alone
        (in-plane tension must not hide delamination), averaged over CRITICAL_MM phase by phase; `valid`
        cells only take part. Residual tension is a fixed prestress. In `patch` cells (under a face load) the
        infill is reported apart as `local`: a traction laid straight on porous infill is not the structure.
        """
        n = len(self.idx)
        strain = self.fem.strains(u)
        corners = self.fem.corner_strains(u)
        index, layer_index = np.zeros((3, 8, n)), np.zeros((3, 8, n))
        mode, road = np.zeros((3, n), int), np.zeros((3, n, 3))

        def check(pid, mask, at, stress, limits, direction):
            cells = np.flatnonzero(mask)
            lam, md = tsai_wu(stress, limits, self.prestress[cells])
            lam_z, md_z = tsai_wu(stress * _LAYER, limits, self.prestress[cells])
            md = np.where(lam_z < lam, md_z, md)
            lam = np.minimum(lam, lam_z)
            if np.isnan(lam).any():
                raise RuntimeError("Invalid stress or failure multiplier")
            layer_index[pid, at, cells] = np.maximum(layer_index[pid, at, cells], 1 / np.maximum(lam_z, 1e-3))
            fi = 1 / np.maximum(lam, 1e-3)
            index[pid, at, cells] = np.maximum(index[pid, at, cells], fi)
            worse = fi > peak[pid, cells]
            hit = cells[worse]
            peak[pid, hit] = fi[worse]
            mode[pid, hit] = (INFILL_MODE[md] if pid == 2 else md)[worse]
            road[pid, hit] = direction[hit] if direction.ndim == 2 else direction

        fraction = self.fraction
        peak = np.zeros((3, n))
        walls = fraction[0] > 0
        for at, corner in enumerate(corners):
            check(0, walls, at, np.einsum("nji,nj->ni", self.wall[walls], corner[walls]) @ self.bead.T,
                  self.strengths[walls], self.tdir)
            for transform, raster, (mask, _) in zip(self.shells, self.rasters, self.skins):
                m = mask & (fraction[1] > 0)
                check(1, m, at, corner[m] @ transform @ self.bead.T, self.strengths[m], raster)
            m = fraction[2] > 0
            check(2, m, at, np.einsum("nij,nj->ni", self.core[m], corner[m]), self.core_limits[m], np.zeros(3))

        # Each material is averaged over its own volume, so a wall never dilutes the infill behind it.
        def spread(values):
            rows = [corner_average(self.vm, self.idx, values[p], CRITICAL_MM, valid * fraction[p]) for p in range(3)]
            return np.where(fraction > 0, rows, 0.)

        by_phase, by_layer = spread(index), spread(layer_index)
        local = np.zeros(n)
        if patch is not None:
            apart = by_phase.copy()
            apart[2, patch] = 0
            if (apart.max(axis=0) * valid).max() > 0:    # nothing but loaded infill: judge it after all
                local = np.where(patch & valid, by_phase[2], 0.)
                by_phase, by_layer[2, patch] = apart, 0
        return SimpleNamespace(u=u, strain=strain, valid=valid, index=peak, mode=mode, road=road, local=local,
                               r=by_phase.max(axis=0), phase=by_phase.argmax(axis=0), rz=by_layer.max(axis=0))

    def free_cells(self, held_nodes):
        """Cells that touch no acting support and no load: idealised ones concentrate stress no real one has."""
        return ~np.isin(self.fem.enodes, held_nodes).any(axis=1)

    def describe(self, run, j):
        """(point CAD, phase, mode, crack normal CAD) of the critical cell j."""
        p = run.phase[j]
        # Name the mode from the worst raw cell inside the averaging window of the critical point.
        window = max(CRITICAL_MM, 1.5 * self.vm.spacing.max())
        near = np.flatnonzero(run.valid & (self.fraction[p] > 0)
                              & (np.linalg.norm(self.centres - self.centres[j], axis=1) <= window))
        k = near[run.index[p, near].argmax()] if len(near) else j
        normal = fracture_normal(run.mode[p, k], self.stiffness[k] @ run.strain[k], run.road[p, k])
        return (tuple(map(float, self.vm.to_cad(self.centres[j]))), PHASES[p], MODES[int(run.mode[p, k])],
                tuple(map(float, self.vm.to_cad(normal))))


def _vector(value, what):
    v = np.asarray(value, float)
    if v.shape != (3,) or not np.isfinite(v).all() or not np.any(v):
        raise ValueError(f"{what} must be a nonzero vector of three finite values")
    return v


def _check(supports, cases):
    if not cases:
        raise ValueError("Add at least one load case")
    if len({c.name for c in cases}) != len(cases):
        raise ValueError("Load case names must be different")
    for c in cases:
        if not c.loads:
            raise ValueError(f"{c.name}: add at least one load")
        if c.cycles is not None and not (np.isfinite(c.cycles) and c.cycles > 0):
            raise ValueError(f"{c.name}: cycles must be a positive number")
        if not (np.isfinite(c.R) and -10 <= c.R < 1):
            raise ValueError(f"{c.name}: R is min load / max load, from -10 to below 1 (0 on/off, -1 reversed)")
        for load in c.loads:
            if isinstance(load, (FaceLoad, HoleLoad)):
                _vector(load.force_n, "Force")
            elif isinstance(load, TorqueLoad):
                _vector(load.axis, "Torque axis")
                if not (np.isfinite(load.moment_nmm) and load.moment_nmm):
                    raise ValueError("The moment must be a nonzero number of N*mm")
            else:
                raise ValueError(f"{c.name}: unknown load {type(load).__name__}")
    if not (len(supports.boxes) or len(supports.screws) or supports.table):
        raise ValueError("Nothing holds the part: add a clamped face, a screw or a support")


def _load_vector(fem, vm, load):
    """Nodal forces (n_nodes,3) of one load on this model, or None when the model has no faces for it."""
    if isinstance(load, HoleLoad):
        return load_shapes.bearing(fem, vm, load.hole, load.force_n)
    faces = submodel.faces_in_box(fem, vm, load.box, "Load")[0]
    if not len(faces):
        return None
    if isinstance(load, FaceLoad):
        return load_shapes.traction(fem, vm, faces, load.force_n)
    return load_shapes.torque(fem, vm, faces, load.moment_nmm, load.axis)


def _constraints(fem, vm, supports):
    clamped = np.zeros(0, int)
    for box in supports.boxes:
        faces = submodel.faces_in_box(fem, vm, box, "Fixed")[0]
        if not len(faces):
            raise ValueError("Fixed box misses all exposed face centers at this voxel size")
        clamped = np.union1d(clamped, faces)
    info, warnings, directional = [], [], []
    if len(supports.screws) or supports.table:
        fixture = fasteners.build(fem, vm, supports.screws, supports.table)
        directional = submodel.as_directions(fixture.cons)
        info, warnings = list(fixture.info), list(fixture.warnings)
    return build_constraints([(clamped, None)], directional), clamped, info, warnings


def _directions(case):
    """(sign, size) of the load peaks of one cycle."""
    return [(1, 1.0)] + ([(-1, -case.R)] if case.R < 0 else [])


def _solve_all(domain, system, forces, cases, linear, start, cache, val=None):
    """Displacements and active supports of every case and direction. `val(key)`: imposed displacements,
    `start(key)`: (u0, active0) guess."""
    out = {}
    for case in cases:
        for sign, _ in _directions(case):
            key = case.name, sign
            if linear and sign < 0:
                u, act = -out[case.name, 1][0], out[case.name, 1][1]
            else:
                u0, a0 = start(key)
                u, act, _ = system.solve(sign * forces[case.name], val=None if val is None else val(key),
                                         x0=u0, act0=a0, cache=cache, tol=1e-8 if linear else 1e-7)
            out[key] = u, act
    return out


def _patch(domain, nodes):
    """Cells next to face-loaded nodes, or None."""
    if not len(nodes):
        return None
    points = domain.fem.node_xyz[nodes]
    reach = np.clip(np.sort(np.ptp(points, axis=0))[1], *PATCH_MM)
    return cKDTree(points).query(domain.centres)[0] <= reach


def _runs(domain, cons, solved, loaded, faced, warnings=None):
    out = {}
    for key, (u, act) in solved.items():
        valid = domain.free_cells(np.concatenate((cons.nodes[act.any(axis=1)], loaded[key[0]])))
        if not valid.any() and warnings is not None:
            warnings.append(f"{key[0]}: every cell touches a support or a load, so the safety factor includes "
                            "the stress peaks of the idealised supports: use a finer mesh")
            valid[:] = True
        out[key] = domain.judge(u, valid, _patch(domain, faced[key[0]]))
    return out


def _touching(cons, u):
    """Supports that the displacements u (n_nodes,3) of a similar solution press on."""
    along = np.einsum("kji,kj->ki", cons.Q, u[cons.nodes])
    return cons.comp & (~cons.uni | (along <= 1e-9 * max(np.abs(u).max(), 1e-30)))


def _refine(refine, box, settings, material, part, supports, cases, forces, solved, z0):
    """Solve one box of the part on a finer grid, its cut faces following the coarse displacements."""
    vm, fem = part.vm, part.fem
    nodes = {(c.name, i): np.flatnonzero(np.any(_load_vector(fem, vm, load) != 0, axis=1))
             for c in cases for i, load in enumerate(c.loads)}
    margin = submodel.margin(vm)
    box = submodel.grow(box, [fem.node_xyz[n] @ vm.R for n in nodes.values()], margin)
    spacing = submodel.fine_spacing(vm, box, vm.to_cad(part.centres))
    if spacing is None:
        raise ValueError("the box with its loads is too large to refine")
    piece = submodel.cut(refine(submodel.context(box), spacing), box)
    cons = submodel.constraints(piece, supports, fem, vm)

    forces_sub, loaded, faced = {}, {}, {}
    for c in cases:
        total = np.zeros((piece.fem.n_nodes, 3))
        face = np.zeros(piece.fem.n_nodes, bool)
        for i, load in enumerate(c.loads):
            if submodel.inside(box, fem.node_xyz[nodes[c.name, i]] @ vm.R).any():
                shape = _load_vector(piece.fem, piece.sm.vm, load)
                if shape is None:
                    raise ValueError("a load finds no faces on the finer grid")
                total += shape
                if isinstance(load, FaceLoad):
                    face |= np.any(shape != 0, axis=1)
        faced[c.name] = np.flatnonzero(face)
        forces_sub[c.name] = total
        loaded[c.name] = np.flatnonzero(np.any(total != 0, axis=1))

    domain = _Domain(piece.sm, settings, material, piece.fem, z0)
    system = piece.fem.system(piece.fem.assemble(domain.stiffness), cons)
    position = np.searchsorted(cons.nodes, piece.cut_nodes)
    coarse = {}

    def at_nodes(key):
        if key not in coarse:
            coarse[key] = fem.interpolate(solved[key][0], piece.fem.node_xyz)
        return coarse[key]

    def val(key):
        out = cons.val.copy()
        out[position] = at_nodes(key)[piece.cut_nodes]
        return out

    def start(key):
        u0 = at_nodes(key)
        return u0.ravel(), _touching(cons, u0)

    linear = not (cons.comp & cons.uni).any()
    subsolved = _solve_all(domain, system, forces_sub, cases, linear, start, system.cache, val)
    runs = _runs(domain, cons, subsolved, loaded, faced)
    near_cut = piece.near_cut(margin)
    for run in runs.values():    # still averaged over, never searched
        run.valid = run.valid & ~near_cut
    covered = piece.covered(box, vm.to_cad(part.centres), part.centres, margin)
    if not any(run.valid.any() for run in runs.values()):
        raise ValueError("no cell of the refined box is free of supports, loads and cut")
    return domain, runs, covered


def study(sm, settings, material, supports, cases, *, with_field=False, warm=None, refine=None) -> Study:
    """Solve every load case on the sliced part and report where and how it breaks.

    Each case (and its reversed peak when R < 0) is solved on its own, because one-sided supports make the
    answer depend on the load direction. Cells touching an acting support or a load take no part.
    refine(box_cad, (dx,dy,dz)) -> SlicedModel re-slices a region on a finer build-frame grid with the same
    rotation; it may return more than the box (the box asked already holds a margin of surroundings).
    """
    vm = sm.vm
    if ndimage.label(vm.mask)[1] != 1:
        raise ValueError("The voxel mesh must contain one face-connected solid")
    cases = list(cases)
    _check(supports, cases)
    fem = VoxelFEM(sm.idx, vm.spacing, vm.origin)
    cons, clamped, info, warnings = _constraints(fem, vm, supports)

    forces, loaded, faced = {}, {}, {}
    fully_held = cons.nodes[(cons.comp & ~cons.uni).all(axis=1)]
    for c in cases:
        total = np.zeros((fem.n_nodes, 3))
        face = np.zeros(fem.n_nodes, bool)
        for load in c.loads:
            shape = _load_vector(fem, vm, load)
            if shape is None:
                raise ValueError("Load box misses all exposed face centers at this voxel size")
            touched = np.flatnonzero(np.any(shape != 0, axis=1))
            if np.intersect1d(clamped, touched).size:
                raise ValueError("Fixed and loaded surfaces share nodes. Separate the boxes or refine the mesh")
            lost = np.linalg.norm(shape[np.intersect1d(touched, fully_held)], axis=1).sum()
            if lost > 0.1 * np.linalg.norm(shape, axis=1).sum():
                warnings.append(f"{c.name}: part of a load acts directly on a support and never stresses the part")
            total += shape
            if isinstance(load, FaceLoad):
                face[touched] = True
        faced[c.name] = np.flatnonzero(face)
        forces[c.name] = total
        loaded[c.name] = np.flatnonzero(np.any(total != 0, axis=1))

    z0 = vm.origin[2] + sm.idx[:, 2].min() * vm.spacing[2]
    part = _Domain(sm, settings, material, fem, z0)
    cracked = part.prestress[:, 2] >= part.strengths[:, 4]
    if cracked.any():
        warnings.append(f"Residual print stress ({part.prestress[cracked, 2].max():.0f} MPa) reaches the interlayer "
                        f"strength in {cracked.sum()} cells: the safety factor near 0 means the part is predicted "
                        "to crack while printing, whatever the load. Check material, temperatures and units")
    system = fem.system(fem.assemble(part.stiffness), cons)
    linear = not (cons.comp & cons.uni).any()
    warm = warm or {}
    cache = warm.get("cache", {})
    previous = warm.get("solutions", {})

    def start(key):
        u0, a0 = previous.get(key, (None, None))
        if u0 is None:
            return None, None
        if u0.size == fem.ndof and a0.shape == cons.comp.shape:
            return u0, None if linear else a0
        # Another cell size: only a first guess, but it saves most of the search for the contact.
        u0 = warm["fem"].interpolate(u0, fem.node_xyz)
        return u0.ravel(), None if linear else _touching(cons, u0)

    solved = _solve_all(part, system, forces, cases, linear, start, cache)
    del system
    runs = _runs(part, cons, solved, loaded, faced, warnings)

    subs, covered = [], np.zeros(len(sm.idx), bool)
    if refine is not None:
        points = []
        for c in cases:
            sign, size = max(_directions(c), key=lambda d: (runs[c.name, d[0]].r * d[1])[runs[c.name, d[0]].valid].max())
            run = runs[c.name, sign]
            points.append(vm.to_cad(part.centres[np.flatnonzero(run.valid)[run.r[run.valid].argmax()]]))
        cache.pop("ml", None)    # the coarse hierarchy is hundreds of MB; the boxes need the room
        for label, box in submodel.regions(vm, supports, points):
            try:
                domain, sub_runs, hidden = _refine(refine, box, settings, material, part, supports, cases,
                                                   forces, solved, z0)
            except (ValueError, RuntimeError) as error:
                warnings.append(f"{label} not refined ({error}): the coarse result is used there")
                continue
            subs.append((domain, sub_runs))
            covered |= hidden
            info.append(f"{label}: refined to {domain.vm.spacing[0]:.2f} mm, {len(domain.idx)} cells")

    for run in runs.values():
        run.valid = run.valid & ~covered
    domains = [(part, runs), *subs]

    results, peaks = [], []
    for c in cases:
        best, worst_z, displacement = None, 0., 0.
        for sign, size in _directions(c):
            key = c.name, sign
            displacement = max(displacement, size * np.linalg.norm(solved[key][0].reshape(-1, 3), axis=1).max())
            for domain, table in domains:
                run = table[key]
                if not run.valid.any():
                    continue
                r = run.r * size
                j = np.flatnonzero(run.valid)[r[run.valid].argmax()]
                worst_z = max(worst_z, (run.rz * size)[run.valid].max())
                if best is None or r[j] > best[0]:
                    best = r[j], domain, run, j
        if best is None or best[0] <= 0:
            raise RuntimeError("No finite failure multiplier found. Refine the mesh and check the load")
        local = max((table[c.name, sign].local.max() * size
                     for _, table in domains for sign, size in _directions(c)), default=0.)
        if local > best[0]:
            warnings.append(f"{c.name}: the infill right under the loaded face reaches safety {1 / local:.2f} "
                            f"(structure {1 / best[0]:.2f}): spread the load or add walls or skins there, "
                            "or it may crush locally")
        point, phase, mode, normal = best[1].describe(best[2], best[3])
        life = scale = None
        if c.cycles is not None:
            life, scale = _fatigue(c, domains)
        peaks.append(best[0])
        results.append(CaseResult(c.name, float(1 / best[0]), float(1 / max(worst_z, 1 / _UNLOADED)),
                                  float(displacement), point, phase, mode, normal, life, scale))

    governing = int(np.argmax(peaks))
    field = None
    if with_field:
        field = _field(part, runs, subs, solved, covered, cases, results, governing)
    return Study(results, governing, field, info, list(dict.fromkeys(warnings)),
                 dict(solutions=solved, cache=cache, fem=fem))


def _fatigue(case, domains):
    """Cycles to failure and the load multiplier that still reaches case.cycles."""
    A, b, R = fatigue.BASQUIN_A, fatigue.BASQUIN_B, case.R
    peak, opposite, reversing = [], [], []
    for domain, table in domains:
        run = table[case.name, 1]
        keep = run.valid
        r = np.where(run.valid, run.r, 0.)
        if R < 0:
            back = table[case.name, -1]
            keep = keep | back.valid
            opposite.append(np.where(back.valid, back.r * -R, 0.)[keep])
            # The stress inverts where the two load directions do negative work on each other.
            reversing.append(np.einsum("ni,nij,nj->n", run.strain, domain.stiffness, back.strain)[keep] < 0)
        peak.append(r[keep])
    peak = np.concatenate(peak)
    opposite = np.concatenate(opposite) if R < 0 else None
    reversing = np.concatenate(reversing) if R < 0 else None
    life = fatigue.cycles(peak, R, A, b, opposite, reversing).min()
    scale = fatigue.allowable_scale(case.cycles, R, A, b, peak, opposite, reversing)
    return float(min(life, _MAX_CYCLES)), float(min(scale, _UNLOADED))


def _field(part, runs, subs, solved, covered, cases, results, governing):
    """Cell-centre fields of the global grid: safety is the minimum over cases, the rest the governing case."""
    vm, fem = part.vm, part.fem
    name = cases[governing].name
    n = len(part.idx)
    safety, interlayer = np.full(n, np.inf), np.full(n, np.inf)
    if subs:    # every refined cell is shown on the coarse cell that holds it, or the nearest one
        grid = fem.element_grid()
        near = ndimage.distance_transform_edt(grid < 0, sampling=vm.spacing, return_distances=False,
                                              return_indices=True)
        nearest = grid[tuple(near)]
        maps = [nearest[tuple(np.clip(np.floor((domain.centres - vm.origin) / vm.spacing).astype(int),
                                      0, np.array(grid.shape) - 1).T)] for domain, _ in subs]

    shown = None
    with np.errstate(divide="ignore"):
        for c, result in zip(cases, results):
            floor, lowest = np.nextafter(result.safety_factor, np.inf), result.interlayer_safety_factor
            for sign, size in _directions(c):
                run = runs[c.name, sign]
                r = run.r * size
                # Excluded cells must not paint a value at or below the reported minimum.
                value = np.where(run.valid, 1 / r, np.maximum(1 / r, floor))
                value_z = np.clip(1 / (run.rz * size), lowest, _UNLOADED)
                phase = run.phase.astype(float)
                mode = run.mode[run.phase, np.arange(n)].astype(float)
                fine, fine_z = np.full(n, np.inf), np.full(n, np.inf)
                for (domain, table), cell in zip(subs, maps if subs else []):
                    sub = table[c.name, sign]
                    ok = np.flatnonzero(sub.valid)
                    ok = ok[np.argsort(sub.r[ok])]    # the worst cell of each coarse cell is written last
                    at = cell[ok]
                    np.minimum.at(fine, at, 1 / (sub.r[ok] * size))
                    np.minimum.at(fine_z, at, np.clip(1 / (sub.rz[ok] * size), lowest, _UNLOADED))
                    phase[at[covered[at]]] = sub.phase[ok][covered[at]]
                    mode[at[covered[at]]] = sub.mode[sub.phase[ok], ok][covered[at]]
                replaced = covered & (fine < np.inf)
                safety = np.minimum(safety, np.where(replaced, fine, value))
                interlayer = np.minimum(interlayer, np.where(replaced, fine_z, value_z))
                peak = r[run.valid].max(initial=0)
                if replaced.any():
                    peak = max(peak, 1 / fine[replaced].min())
                if c.name == name and (shown is None or peak > shown[0]):
                    shown = peak, sign, size, run, phase, mode

    _, sign, size, run, phase, mode = shown
    u = size * solved[name, sign][0].reshape(-1, 3)
    stress = size * np.einsum("nij,nj->ni", part.stiffness, run.strain)
    normal = stress[:, :3]
    von_mises = np.sqrt(0.5 * np.sum((normal - np.roll(normal, 1, axis=1))**2, axis=1)
                        + 3 * np.sum(stress[:, 3:]**2, axis=1))
    # Zero stress gives an unbounded load multiplier. JSON has no infinity.
    values = np.column_stack((np.minimum(safety, np.finfo(float).max), u[fem.enodes].mean(axis=1), von_mises,
                              normal[:, 2], np.hypot(stress[:, 3], stress[:, 4]), interlayer, part.weld,
                              phase, mode))
    if not np.isfinite(values).all():
        raise RuntimeError("Non-finite stress or displacement field")
    start = part.idx.min(axis=0)
    return dict(origin=(vm.origin + start * vm.spacing).tolist(), spacing=vm.spacing.tolist(),
                columns=list(COLUMNS), cells=[ijk + row for ijk, row in zip((part.idx - start).tolist(), values.tolist())])


def solve(sm, settings, material, fixed_box, load_box, force_n, *, with_field=False):
    """One force spread over the faces of load_box, with fixed_box clamped: Result, plus fields on request."""
    out = study(sm, settings, material, Supports(boxes=(fixed_box,)), [Case("load", [FaceLoad(load_box, force_n)])],
                with_field=with_field)
    c = out.cases[0]
    result = Result(c.safety_factor, c.displacement_mm, c.critical_point_mm, c.phase, c.mode, c.crack_normal,
                    c.interlayer_safety_factor)
    return (result, out.field) if with_field else result
