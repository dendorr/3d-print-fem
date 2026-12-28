"""Nodal force vectors (n_nodes,3) in N, build frame, from loads given in CAD coordinates (mm, N, N*mm).

`faces` is an (F,4) array of node ids: a selection of `fem.surface_faces(vm.mask)[0]`.
Every function delivers exactly the requested resultant force and moment.
"""
import numpy as np


def _areas(fem, faces):
    extent = np.ptp(fem.node_xyz[faces], axis=1)
    return np.where(extent > 1e-9, extent, 1.0).prod(1)  # faces are axis-aligned rectangles


def _tributary(fem, faces):
    if not len(faces):
        raise ValueError("No exposed faces selected for the load")
    return np.bincount(faces.ravel(), np.repeat(_areas(fem, faces) / 4, 4), fem.n_nodes)


def _couple(x, w, moment):
    """Forces w * (omega cross r): zero resultant, resultant moment exactly `moment`."""
    r = x - w @ x / w.sum()
    inertia = (w * (r**2).sum(1)).sum() * np.eye(3) - (r * w[:, None]).T @ r
    if np.linalg.cond(inertia) > 1e10:
        raise ValueError("The loaded faces are too small to carry this moment")
    return w[:, None] * np.cross(np.linalg.solve(inertia, moment), r)


def traction(fem, vm, faces, force):
    """Uniform traction with resultant `force` (N, CAD) and no moment about the area centroid of `faces`."""
    w = _tributary(fem, faces)
    return np.outer(w / w.sum(), vm.R @ np.asarray(force, float))


def torque(fem, vm, faces, moment, axis):
    """Pure couple of `moment` N*mm about the CAD direction `axis`: no resultant force, tangential forces
    growing with the distance from the axis."""
    axis = np.asarray(axis, float)
    return _couple(fem.node_xyz, _tributary(fem, faces), vm.R @ axis / np.linalg.norm(axis) * moment)


def hole_faces(fem, vm, faces, center, axis, radius, lo, hi):
    """Mask over `faces` (from fem.exposed_faces()) of a bore wall: faces looking into the void within
    `radius` of the axis, between `lo` and `hi` mm from `center` along `axis` (CAD)."""
    axis = np.asarray(axis, float)
    d = faces["void"] @ vm.R - center
    s = d @ axis
    radial = np.linalg.norm(d - np.outer(s, axis), axis=1)
    return ((radial < radius + 0.25 * vm.spacing.min()) & (s >= lo) & (s <= hi)
            & (np.abs(faces["normal"] @ vm.R @ axis) < 0.75))


def bearing(fem, vm, hole, force):
    """A pin pushing a hole wall: radial pressure proportional to the cosine of the angle from `force`,
    on the pushed half only. `force` (N, CAD) must be perpendicular to the hole axis; the resultant is
    `force`, with no moment about hole.center."""
    force = np.asarray(force, float)
    axis, center = np.asarray(hole.axis, float), np.asarray(hole.center, float)
    size = np.linalg.norm(force)
    if not size or abs(force @ axis) > 1e-6 * size:
        raise ValueError("A bearing force must be nonzero and perpendicular to the hole axis")
    f = fem.exposed_faces()
    reach = hole.length / 2 + 0.5 * vm.spacing.max()
    wall = hole_faces(fem, vm, f, center, axis, hole.radius, -reach, reach)
    d = f["center"][wall] @ vm.R - center
    d -= np.outer(d @ axis, axis)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    outward = d @ vm.R.T
    nodes = f["nodes"][wall]
    # |normal . radial| turns the voxel staircase area into the area of the cylinder it approximates.
    w = _areas(fem, nodes) * np.abs((f["normal"][wall] * outward).sum(1)) * np.maximum(d @ force / size, 0)
    if not w.sum():
        raise ValueError("No voxel faces on the pushed side of the hole: refine the voxels")
    weight = np.bincount(nodes.ravel(), np.repeat(w / 4, 4), fem.n_nodes)
    out = np.column_stack([np.bincount(nodes.ravel(), np.repeat(w * outward[:, i] / 4, 4), fem.n_nodes)
                           for i in range(3)])
    push = vm.R @ force
    out *= size**2 / (out.sum(0) @ push)
    out += np.outer(weight / weight.sum(), push - out.sum(0))  # staircase asymmetry
    return out - _couple(fem.node_xyz, weight, np.cross(fem.node_xyz - vm.R @ center, out).sum(0))
