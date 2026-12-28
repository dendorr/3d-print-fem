"""Screws through holes plus a support plane -> node constraints. Inputs in CAD coordinates (mm).

A screw is a shank touching the bore and a head pushing on its seat. No preload, no friction. The shank sits
in a clearance hole, so it only locates the part sideways, at one depth: it cannot resist the part tilting.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .fem import NodeConstraints, build_constraints
from .holes import Hole
from .loads import hole_faces

# Head / clearance hole diameter, estimate from ISO 4762 socket heads (M3 to M8 give 1.55 to 1.62).
HEAD_RATIO = 1.6


@dataclass
class Screw:
    hole: Hole
    head_diameter: float | None = None  # head or washer, mm; default HEAD_RATIO, within the counterbore
    clamp_length: float | None = None   # mm of part under the head from the far end of the bore; default the bore
    head: str = "one_sided"             # one_sided (pushes only) | bonded (holds both ways) | none
    shank: str = "radial"               # radial | lateral (holds both directions across the axis)
    name: str = "screw"


@dataclass
class Support:
    normal: tuple = (0.0, 0.0, 1.0)  # CAD direction in which the support pushes the part
    bonded: bool = False             # False: frictionless, pushes only. True: face glued, all directions held


@dataclass
class Fixture:
    cons: NodeConstraints
    exclude: np.ndarray  # (n_elements,) voxels touching a constraint, to leave out of the critical search
    info: list
    warnings: list


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def build(fem, vm, screws=(), support: Support | None = None) -> Fixture:
    if ndimage.label(vm.mask)[1] != 1:
        raise ValueError("The voxel mesh must contain one face-connected solid")
    f = fem.exposed_faces()
    normal, center = f["normal"] @ vm.R, f["center"] @ vm.R
    exclude = np.zeros(len(fem.idx), bool)
    fixed, directional, info, warnings = [], [], [], []

    def cell(d):  # cell size along a CAD direction, and whether the grid is aligned with it
        d = np.abs(vm.R @ d)
        return float(d @ vm.spacing), d.max() > 0.999

    def take(mask):
        exclude[f["elem"][mask]] = True
        return np.unique(f["nodes"][mask])

    if support is not None:
        n = _unit(support.normal)
        h, aligned = cell(n)
        down = normal @ n < -0.5
        height = center @ n
        nodes = take(down & (height <= height[down].min() + (0.25 if aligned else 1.0) * h))
        if support.bonded:
            fixed.append((nodes, None))
        else:
            directional.append((nodes, vm.R @ n, True))
        info.append(f"support: {len(nodes)} nodes ({'bonded' if support.bonded else 'one-sided'})")

    lone = len(screws) == 1 and not (support and support.bonded)
    for screw in screws:
        if screw.head not in ("one_sided", "bonded", "none") or screw.shank not in ("radial", "lateral"):
            raise ValueError(f"{screw.name}: head is one_sided, bonded or none; shank is radial or lateral")
        hole, name, shank = screw.hole, screw.name, screw.shank
        axis = _unit(hole.axis)  # from the support towards the head
        if support and axis @ n < 0:
            if hole.seat_radius:
                warnings.append(f"{name}: the counterbore faces the support")
            else:
                axis = -axis
        if not hole.through:
            warnings.append(f"{name}: blind hole, but the screw model assumes a clearance hole through the part")
        if lone and shank == "radial":
            shank = "lateral"
            warnings.append(f"{name}: a single screw holds sideways in both directions (radial contact alone would "
                            "let the part spin about it; friction is not modelled)")
        clamp = screw.clamp_length or hole.length
        head_d = screw.head_diameter or min(HEAD_RATIO * 2 * hole.radius, 2 * hole.seat_radius or np.inf)
        base = np.asarray(hole.center, float) - axis * hole.length / 2
        h, aligned = cell(axis)

        nodes = take(hole_faces(fem, vm, f, base, axis, hole.radius, -0.25 * h, clamp + 0.5 * h))
        if len(nodes):
            # One ring of bore nodes at mid clamp: holding the whole bore would make the screw a moment joint.
            depth = (fem.node_xyz[nodes] @ vm.R - base) @ axis
            off = np.abs(depth - clamp / 2)
            nodes = nodes[np.abs(depth - depth[off.argmin()]) < 0.25 * h] if aligned else nodes[off <= max(
                0.5 * h, off.min())]
            p = fem.node_xyz[nodes] @ vm.R - base
            radial = p - np.outer(p @ axis, axis)
            radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
            if shank == "radial":
                directional.append((nodes, radial @ vm.R.T, False))
            else:
                e1 = _unit(np.cross(axis, [1, 0, 0] if abs(axis[0]) < 0.9 else [0, 1, 0]))
                directional += [(nodes, vm.R @ e, False) for e in (e1, np.cross(axis, e1))]
        else:
            warnings.append(f"{name}: no voxel faces on the hole wall; refine the voxels or check the hole")
        count = len(nodes)

        nodes = []
        if screw.head != "none":
            d = center - base
            s = d @ axis
            r = np.linalg.norm(d - np.outer(s, axis), axis=1)
            nodes = take((normal @ axis > 0.5) & (np.abs(s - clamp) <= (0.6 if aligned else 1.0) * h)
                         & (r <= head_d / 2 + 0.25 * vm.spacing.max()))
            if len(nodes):
                directional.append((nodes, vm.R @ -axis, screw.head == "one_sided"))
            else:
                warnings.append(f"{name}: no seat found {clamp:.1f} mm up the hole; check the clamped length")
        info.append(f"{name}: hole d {2 * hole.radius:.1f} mm, shank {count} nodes ({shank}), head d "
                    f"{head_d:.1f} mm {len(nodes)} nodes ({screw.head}), clamped {clamp:.1f} mm")

    if support and not support.bonded and all(s.head == "none" for s in screws):
        warnings.append("no screw head holds the part down: only loads that press it on the support can be solved")
    return Fixture(build_constraints(fixed, directional), exclude, info, warnings)
