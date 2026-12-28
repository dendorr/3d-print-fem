"""Finer boxes of the part around screws and critical points (geometry and supports; solver.py solves them).

The box is re-sliced on a finer grid. Where it cuts the part, the displacements of the coarse solution are
imposed (classic submodelling); screws, table and clamped faces act again on the finer faces. Cells near
the cut are not trusted, so there the coarse result stays.
"""
from dataclasses import replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import fasteners
from .fem import VoxelFEM, build_constraints
from .geometry import VoxelModel

CONTEXT_MM = 6.0      # surroundings asked from the slicer, so walls and skins near the cut are the part's own
MAX_CELLS = 30_000    # per box, to keep the solve within a few hundred MB


def margin(vm):
    """Depth in mm from the cut within which a box is not trusted."""
    return max(1.5 * float(vm.spacing[:2].max()), 2.0)


def inside(box, points):
    return np.all((points >= box[0]) & (points <= box[1]), axis=1)


def context(box):
    return [(box[0] - CONTEXT_MM).tolist(), (box[1] + CONTEXT_MM).tolist()]


def faces_in_box(fem, vm, box, name):
    """(F,4) node ids and element ids of the exposed faces whose centre is inside a CAD box."""
    bounds = np.asarray(box, float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
        raise ValueError(f"{name} box needs two ordered XYZ corners in mm")
    f = fem.exposed_faces()
    chosen = inside(bounds, vm.to_cad(fem.node_xyz[f["nodes"]].mean(axis=1)))
    return f["nodes"][chosen], f["elem"][chosen]


def as_directions(cons):
    """NodeConstraints back to build_constraints(directional=...) form, to merge with other supports."""
    k, c = np.nonzero(cons.comp)
    return [(cons.nodes[k], cons.Q[k, :, c], cons.uni[k, c])] if len(k) else []


def regions(vm, supports, points):
    """[(label, box)]: one box per screw, then one per critical point (CAD) not already well inside one."""
    h, m = float(vm.spacing[:2].max()), margin(vm)
    out = []
    for screw in supports.screws:
        hole = screw.hole
        axis = np.asarray(hole.axis, float) / np.linalg.norm(hole.axis)
        head = screw.head_diameter or fasteners.HEAD_RATIO * 2 * hole.radius
        reach = hole.length / 2 + m + 3.0
        ends = np.asarray(hole.center, float) + np.outer([-reach, reach], axis)
        half = (head / 2 + m + max(3.0, 2 * h)) * np.sqrt(np.clip(1 - axis**2, 0, 1))
        out.append((f"Box around {screw.name}", np.array([ends.min(0) - half, ends.max(0) + half])))
    half = m + max(4.0, 3 * h)
    for p in points:
        if not any(np.all((p >= box[0] + m) & (p <= box[1] - m)) for _, box in out):
            where = ", ".join(f"{v:.0f}" for v in p)
            out.append((f"Box around the critical point ({where})", np.array([p - half, p + half])))
    return out


def grow(box, groups, pad):
    """Enlarge the box until every group of points (a loaded patch) it touches is whole inside, pad from its faces."""
    box = np.array(box, float)
    for _ in range(len(groups) + 1):
        for points in groups:
            if inside(box, points).any():
                box = np.array([np.minimum(box[0], points.min(0) - pad), np.maximum(box[1], points.max(0) + pad)])
    return box


def fine_spacing(vm, box, centres):
    """Half the coarse cell (layers already finer stay), coarser if the box would not fit; None if no gain."""
    coarse = vm.spacing
    fine = np.minimum(coarse, 0.5 * coarse[0])
    cells = inside(box, centres).sum() * np.prod(coarse / fine)
    if cells > MAX_CELLS:
        fine = np.minimum(coarse, fine * (cells / MAX_CELLS) ** (1 / 3))
    return None if fine[0] > coarse[0] / 1.2 else tuple(map(float, fine))


class _CutFEM(VoxelFEM):
    """A box cut out of the part: faces on the cut are not part surface, so no load or support takes them."""

    def __init__(self, idx, spacing, origin, part):
        super().__init__(idx, spacing, origin)
        self.part = part    # bool grid of the surroundings, same origin and spacing

    def on_cut(self, faces):
        cell = np.floor((faces["void"] - self.origin) / self.spacing).astype(int)
        ok = np.all((cell >= 0) & (cell < self.part.shape), axis=1)
        out = np.zeros(len(cell), bool)
        out[ok] = self.part[tuple(cell[ok].T)]
        return out

    def exposed_faces(self, mask=None):
        faces = super().exposed_faces(mask)
        keep = ~self.on_cut(faces)
        return {k: v[keep] for k, v in faces.items()}


class Piece:
    """The cropped sliced model, its FEM and the nodes on the cut."""

    def __init__(self, sm, fem):
        self.sm, self.fem = sm, fem
        every = VoxelFEM.exposed_faces(fem)
        self.cut_nodes = np.unique(every["nodes"][fem.on_cut(every)])
        self._tree = cKDTree(fem.node_xyz[self.cut_nodes]) if len(self.cut_nodes) else None

    def _far(self, points, depth):
        if self._tree is None:
            return np.ones(len(points), bool)
        return self._tree.query(points)[0] > depth

    def near_cut(self, depth):
        return ~self._far(self.sm.vm.centers_build(self.sm.idx), depth)

    def covered(self, box, centres_cad, centres, depth):
        """Coarse cells this box replaces: inside it and deeper than `depth` from the cut."""
        out = inside(box, centres_cad)
        out[out] = self._far(centres[out], depth)
        return out


def cut(sm, box) -> Piece:
    """Keep the cells of a finer SlicedModel whose centre is inside the CAD box."""
    vm = sm.vm
    keep = inside(box, vm.to_cad(vm.centers_build(sm.idx)))
    if not keep.any():
        raise ValueError("the finer grid has no cells in the box")
    low = np.maximum(sm.idx[keep].min(0) - 1, 0)
    high = np.minimum(sm.idx[keep].max(0) + 2, vm.mask.shape)
    window = tuple(slice(a, b) for a, b in zip(low, high))
    part = vm.mask[window]
    mask = np.zeros(part.shape, bool)
    mask[tuple((sm.idx[keep] - low).T)] = True
    # Pieces that do not reach the cut would float free, unless the box holds the whole part.
    label, count = ndimage.label(mask)
    if count > 1:
        reach = ndimage.binary_dilation(part & ~mask) & mask
        held = np.unique(label[reach])
        if len(held):
            mask = np.isin(label, held[held > 0])
            keep[keep] = mask[tuple((sm.idx[keep] - low).T)]
    idx = sm.idx[keep] - low
    origin = vm.origin + low * vm.spacing
    cells = {name: None if getattr(sm, name) is None else np.asarray(getattr(sm, name))[keep]
             for name in ("f_wall", "f_shell", "f_inf", "tdir", "surface", "rho_inf", "bond", "residual_mpa")}
    cropped = replace(sm, vm=VoxelModel(mask, origin, vm.h, vm.R, vm.layer_mm), idx=idx, **cells)
    return Piece(cropped, _CutFEM(idx, vm.spacing, origin, part))


def constraints(piece, supports, coarse_fem, coarse_vm):
    """Cut nodes imposed (all directions), clamped boxes, screws and table on the finer faces."""
    fem, vm = piece.fem, piece.sm.vm
    fixed = [(piece.cut_nodes, None)]
    for box in supports.boxes:
        fixed.append((np.unique(faces_in_box(fem, vm, box, "Fixed")[0]), None))
    directional = []
    table, screws = supports.table, list(supports.screws)
    if screws:
        # fasteners.build takes two decisions from the support and the screw count; take them for the whole
        # part here, because the table is added below from the part's own lowest plane, not the box's.
        lone = len(screws) == 1 and not (table and table.bonded)
        for i, s in enumerate(screws):
            axis = np.asarray(s.hole.axis, float)
            if table and axis @ np.asarray(table.normal, float) < 0 and not s.hole.seat_radius:
                axis = -axis
            screws[i] = replace(s, hole=replace(s.hole, axis=tuple(axis)),
                                shank="lateral" if lone and s.shank == "radial" else s.shank)
        if len(screws) == 1 and not lone:
            screws *= 2    # parallel directions add nothing
        # A box may be in several pieces (all held by the cut): skip the one-solid check of build.
        stand_in = VoxelModel(np.ones((1, 1, 1), bool), vm.origin, vm.h, vm.R, vm.layer_mm)
        directional += as_directions(fasteners.build(fem, stand_in, screws).cons)
    if table:
        n = np.asarray(table.normal, float) / np.linalg.norm(table.normal)

        def heights(model, faces):
            down = (faces["normal"] @ model.R) @ n < -0.5
            return down, (faces["center"] @ model.R) @ n

        down, height = heights(coarse_vm, coarse_fem.exposed_faces())
        plane = height[down].min()
        along = np.abs(coarse_vm.R @ n)
        faces = fem.exposed_faces()
        down, height = heights(vm, faces)
        nodes = np.unique(faces["nodes"][down & (height <= plane + 0.5 * along @ (coarse_vm.spacing + vm.spacing))])
        if table.bonded:
            fixed.append((nodes, None))
        else:
            directional.append((nodes, vm.R @ n, True))
    return build_constraints(fixed, directional)
