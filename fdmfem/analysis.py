"""Compare a finite set of process changes at a fixed build orientation."""
from dataclasses import asdict, replace
from itertools import product
import math

import numpy as np

from .geometry import load_mesh, voxelize_mesh
from .materials import material_for
from .slicer import PrintSettings, slice_model
from .solver import solve


def selection(value, mesh):
    """Select an extreme voxel face, or an explicit box in part coordinates."""
    if not isinstance(value, str):
        return value
    if value not in ("X-", "X+", "Y-", "Y+", "Z-", "Z+"):
        raise ValueError("Choose an outer face or a pair of XYZ points in mm.")
    indices = np.argwhere(mesh.mask)
    bounds = mesh.origin + np.array([indices.min(0), indices.max(0) + 1]) * mesh.spacing
    axis = "XYZ".index(value[0])
    bounds[:, axis] = bounds[int(value[1] == "+"), axis]
    return bounds + np.array([[-1], [1]]) * mesh.spacing * 1e-5


def compare(catalog, model, printer, filament, process, fixed, loaded, force_n,
            target, voxel_mm, walls=(), infill_pct=(), material_file=None, progress=None,
            layer_resolved=False):
    """Compare candidate settings without retaining full solution fields."""
    return _run(catalog, model, printer, filament, process, fixed, loaded, force_n, target,
                voxel_mm, walls, infill_pct, material_file, progress, layer_resolved, with_field=False)


def analyze(catalog, model, printer, filament, process, fixed, loaded, force_n,
            target, voxel_mm, walls=None, infill_pct=None, material_file=None, progress=None,
            layer_resolved=False):
    """Solve one candidate and include the cell fields in the current build orientation.

    Each row contains i, j, k, minimum phase safety factor, three center displacements
    (mm), von Mises stress, signed normal stress along Z and Z-plane shear magnitude
    (MPa). A nominal layer grid models perfectly bonded material at uniform pitch.
    """
    return _run(catalog, model, printer, filament, process, fixed, loaded, force_n, target,
                voxel_mm, walls, infill_pct, material_file, progress, layer_resolved, with_field=True)


def _run(catalog, model, printer, filament, process, fixed, loaded, force_n,
         target, voxel_mm, walls, infill_pct, material_file, progress, layer_resolved, *, with_field):
    if not isinstance(layer_resolved, bool):
        raise ValueError("layer_resolved must be a boolean.")
    if not math.isfinite(target) or target < 1:
        raise ValueError("The required safety factor must be at least one.")
    if not math.isfinite(voxel_mm) or voxel_mm <= 0:
        raise ValueError("Voxel size must be positive.")
    config = catalog.settings(printer, filament, process)
    material = material_for(config, material_file)
    base = PrintSettings.from_bambu(config)
    if with_field:
        counts = [base.wall_loops if walls is None else walls]
        fills = [base.sparse_infill_density * 100 if infill_pct is None else infill_pct]
    else:
        counts = [base.wall_loops, *walls]
        fills = [base.sparse_infill_density * 100, *infill_pct]
    if any(type(n) is not int or n < 1 for n in counts):
        raise ValueError("Wall counts must be positive integers.")
    if not all(type(n) in (float, int) and 0 < n <= 100 for n in fills):
        raise ValueError("Infill must be above 0 and at most 100 percent.")
    counts, fills = sorted(set(counts)), sorted(set(fills))
    triangles = load_mesh(model)
    size = np.ptp(triangles.reshape(-1, 3), axis=0)
    volume = catalog.volume(printer)
    if np.any(size > np.asarray(volume) + 1e-5):
        raise ValueError(f"Part {size.round(2)} mm exceeds the usable volume {volume} mm.")
    mesh = voxelize_mesh(triangles, np.eye(3), voxel_mm,
                         layer_mm=base.layer_height if layer_resolved else None)
    elements = int(mesh.mask.sum())
    if not elements or elements > 100_000:
        raise ValueError(f"{elements} solid cells. Adjust voxel size or layer mode to use 1 to 100,000.")
    support = selection(fixed, mesh)
    load = selection(loaded, mesh)
    rows = []
    for i, (n, pct) in enumerate(product(counts, fills), 1):
        if progress:
            progress(f"Solving {i} of {len(counts)*len(fills)}   |   {n} walls, {pct:g}% infill")
        # A full-density trial uses parallel lines, not a fully dense grid of crossing roads.
        pattern = "rectilinear" if pct == 100 else base.sparse_infill_pattern
        settings = replace(base, wall_loops=n, sparse_infill_density=pct / 100,
                           sparse_infill_pattern=pattern)
        sliced = slice_model(mesh, settings, material)
        result = solve(sliced, settings, material, support, load, force_n, with_field=with_field)
        if with_field:
            result, field = result
        if not math.isfinite(result.safety_factor) or not math.isfinite(result.displacement_mm):
            raise ValueError("Non-finite FEM result. Check the mesh and load regions.")
        row = dict(walls=n, infill_pct=pct, pattern=pattern, mass_g=float(sliced.mass_g),
                   meets_target=bool(result.safety_factor >= target), **asdict(result))
        if with_field:
            return dict(field=field, result=row, layer_mm=base.layer_height)
        rows.append(row)
    passing = [r for r in rows if r["meets_target"]]
    best = min(passing, key=lambda r: (r["mass_g"], -r["safety_factor"]), default=None)
    return dict(printer=printer, filament=filament, process=process, catalog=catalog.version,
                filament_id=config["filament_id"],
                material=asdict(material), size_mm=size.tolist(), voxel_mm=voxel_mm, elements=elements,
                force_n=list(force_n), fixed_mm=np.asarray(support).tolist(), loaded_mm=np.asarray(load).tolist(),
                target=target, layer_mm=base.layer_height, layer_resolved=layer_resolved,
                pattern=base.sparse_infill_pattern,
                nozzle_c=config["nozzle_temperature"], fan_min_pct=config["fan_min_speed"],
                fan_max_pct=config["fan_max_speed"], baseline=[base.wall_loops, base.sparse_infill_density*100],
                recommendation=best, candidates=rows,
                scope="Estimated linear static response only. Check mesh convergence and test the printed part.")
