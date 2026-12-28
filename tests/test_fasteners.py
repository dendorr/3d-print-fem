"""Loads with exact resultants, and screwed parts on a support."""
import unittest

import numpy as np

from fdmfem import loads
from fdmfem.fasteners import Screw, Support, build
from fdmfem.fem import VoxelFEM
from fdmfem.geometry import VoxelModel, rotation_to_z, voxelize_mesh
from fdmfem.holes import Hole, find_holes
from tests.test_fem import isotropic
from tests.test_holes import H, counterbored

RADIUS = 2.2


def plate(hole_x=(8, 20), h=1.0, layer=None, size=(40, 16, 4), R=np.eye(3)):
    """Voxel plate with vertical holes on its mid line, and the matching Hole list in CAD coordinates."""
    dz = layer or h
    n = (round(size[0] / h), round(size[1] / h), round(size[2] / dz))
    x, y = (np.indices(n[:2]) + 0.5) * h
    mask = np.ones(n[:2], bool)
    for cx in hole_x:
        mask &= np.hypot(x - cx, y - size[1] / 2) > RADIUS
    vm = VoxelModel(np.repeat(mask[:, :, None], n[2], 2), np.zeros(3), h, R, layer)
    fem = VoxelFEM(np.argwhere(vm.mask), vm.spacing, vm.origin)
    holes = [Hole(tuple(np.array([cx, size[1] / 2, size[2] / 2]) @ R), tuple(np.array([0.0, 0, 1]) @ R),
                  RADIUS, size[2], 0.0, True) for cx in hole_x]
    return vm, fem, holes


def faces_where(fem, vm, test):
    f = fem.exposed_faces()
    return f["nodes"][test(f["center"], f["normal"])]


def tip(fem, vm, at=40):
    return faces_where(fem, vm, lambda c, n: (abs(c[:, 0] - at) < 1e-9) & (abs(n[:, 0]) > 0.5))


def solve(fem, fixture, F):
    system = fem.system(fem.assemble(np.broadcast_to(isotropic(), (len(fem.idx), 6, 6))), fixture.cons)
    u, _, iterations = system.solve(F)
    return u.reshape(-1, 3), system.reactions(u, F), iterations


class LoadTests(unittest.TestCase):
    def check(self, fem, F, force, moment, about):
        np.testing.assert_allclose(F.sum(0), force, atol=1e-9)
        np.testing.assert_allclose(np.cross(fem.node_xyz - about, F).sum(0), moment, atol=1e-9)

    def test_resultants(self):
        R = rotation_to_z(np.array([0.0, 1, 0]))  # build frame differs from CAD
        vm, fem, holes = plate((13,), layer=0.5, R=R)
        force = np.array([3.0, -20, 7]) @ R
        faces = faces_where(fem, vm, lambda c, n: (n[:, 2] > 0.5) & (c[:, 0] > 30))
        area = np.ptp(fem.node_xyz[faces], axis=1)[:, :2].prod(1)
        middle = area @ fem.node_xyz[faces].mean(1) / area.sum()
        self.check(fem, loads.traction(fem, vm, faces, force), R @ force, 0, middle)

        axis = np.array([1.0, 2, -1]) / np.sqrt(6)
        self.check(fem, loads.torque(fem, vm, faces, 500.0, axis), 0, R @ axis * 500, (1, 2, 3))

        hole = holes[0]
        push = np.array([30.0, 40, 0]) @ R  # across the hole axis
        F = loads.bearing(fem, vm, hole, push)
        self.check(fem, F, R @ push, 0, R @ np.array(hole.center))
        used = fem.node_xyz[np.linalg.norm(F, axis=1) > 0] - R @ np.array(hole.center)
        self.assertLess(np.hypot(used[:, 0], used[:, 1]).max(), RADIUS + 1.5)
        self.assertGreater((used @ (R @ push) / 50).min(), -1.01)  # only the pushed half
        with self.assertRaises(ValueError):
            loads.bearing(fem, vm, hole, np.array([0.0, 0, 1]) @ R)


class ScrewTests(unittest.TestCase):
    def test_prying(self):
        vm, fem, holes = plate()
        fixture = build(fem, vm, [Screw(h, name=f"screw {i}") for i, h in enumerate(holes, 1)], Support())
        self.assertEqual(fixture.warnings, [], fixture.warnings)
        self.assertGreater(fixture.exclude.sum(), 0)
        self.assertLess(fixture.exclude.mean(), 0.5)
        F = loads.traction(fem, vm, tip(fem, vm), (0, 0, 60))
        U, R, iterations = solve(fem, fixture, F)
        z = fem.node_xyz[:, 2]
        floor, seat = np.flatnonzero(z < 1e-9), np.flatnonzero(z > 4 - 1e-9)
        hole = np.min([np.hypot(fem.node_xyz[:, 0] - x, fem.node_xyz[:, 1] - 8) for x in (8, 20)], axis=0)
        floor = floor[hole[floor] > RADIUS + 1]  # off the shank
        lifted = floor[U[floor, 2] > 1e-6]
        print(f"\nscrewed plate: {iterations} iterations, {len(lifted)}/{len(floor)} floor nodes lifted, "
              f"screws pull {R[seat, 2].sum():.1f} N for a 60 N load")
        self.assertGreater(len(lifted), 50)
        self.assertGreater(U[floor[fem.node_xyz[floor, 0] > 32], 2].min(), 0)  # the loaded end lifts
        self.assertGreater((np.abs(U[floor, 2]) < 1e-9).sum(), 10)           # something still touches
        self.assertGreater(R[floor, 2].min(), -1e-4 * np.abs(R[:, 2]).max())  # the table only pushes
        self.assertLess(R[seat, 2].max(), 1e-4 * np.abs(R[:, 2]).max())       # the heads only push down
        self.assertLess(R[seat, 2].sum(), -60)                                # prying: more than the load
        np.testing.assert_allclose((R + F).sum(0), 0, atol=60e-4)
        np.testing.assert_allclose(np.cross(fem.node_xyz, R + F).sum(0), 0, atol=60 * 40e-4)

    def test_mirrored_loads(self):
        vm, fem, holes = plate((12, 28))
        fixture = build(fem, vm, [Screw(h) for h in holes], Support())
        a = solve(fem, fixture, loads.traction(fem, vm, tip(fem, vm, 40), (4, 0, 50)))[0]
        b = solve(fem, fixture, loads.traction(fem, vm, tip(fem, vm, 0), (-4, 0, 50)))[0]
        node = {tuple(p): i for i, p in enumerate(fem.node_xyz)}
        mirror = [node[(40 - x, y, z)] for x, y, z in fem.node_xyz]
        np.testing.assert_allclose(b[mirror] * [-1, 1, 1], a, atol=1e-5 * np.abs(a).max())

    def test_build_direction_does_not_change_the_physics(self):
        results = []
        for R in (np.eye(3), rotation_to_z(np.array([0.0, 1, 0]))):
            vm, fem, holes = plate((8, 20), R=R)
            fixture = build(fem, vm, [Screw(h) for h in holes], Support(normal=tuple(np.array([0, 0, 1]) @ R)))
            F = loads.traction(fem, vm, tip(fem, vm), np.array([0, 5.0, 40]) @ R)
            results.append(solve(fem, fixture, F)[0])
        np.testing.assert_allclose(results[0], results[1], atol=1e-6 * np.abs(results[0]).max())

    def test_single_screw(self):
        vm, fem, holes = plate((20,))
        fixture = build(fem, vm, [Screw(holes[0])], Support())
        self.assertIn("single screw", fixture.warnings[0])
        U, R, _ = solve(fem, fixture, loads.traction(fem, vm, tip(fem, vm), (0, 10, -10)))
        self.assertLess(np.abs(U).max(), 5)
        glued = build(fem, vm, [Screw(holes[0])], Support(bonded=True))
        self.assertEqual(glued.warnings, [])

    def test_nothing_holding_down(self):
        vm, fem, holes = plate()
        fixture = build(fem, vm, [Screw(h, head="none") for h in holes], Support())
        self.assertIn("holds the part down", fixture.warnings[-1])
        with self.assertRaisesRegex(ValueError, "lifts off"):
            solve(fem, fixture, loads.traction(fem, vm, tip(fem, vm), (0, 0, 60)))
        with self.assertRaisesRegex(ValueError, "not held"):
            solve(fem, build(fem, vm, support=Support()), loads.traction(fem, vm, tip(fem, vm), (0, 0, -60)))

    def test_detected_counterbore_to_solution(self):
        triangles = counterbored()
        hole = find_holes(triangles)[0]
        vm = voxelize_mesh(triangles, np.eye(3), 1.0, layer_mm=0.5)
        fem = VoxelFEM(np.argwhere(vm.mask), vm.spacing, vm.origin)
        fixture = build(fem, vm, [Screw(hole)], Support())
        print("\n" + "\n".join(fixture.info + fixture.warnings))
        head_nodes = fem.node_xyz[fixture.cons.nodes[fixture.cons.uni.any(1)]]
        self.assertTrue((np.abs(head_nodes[:, 2] - (H - 3)) < 0.5).sum() > 8)  # seat on the counterbore floor
        self.assertEqual(len(fixture.warnings), 1)  # only the single-screw note
        side = faces_where(fem, vm, lambda c, n: (n[:, 0] > 0.5) & (c[:, 0] > 14.5))
        U, R, _ = solve(fem, fixture, loads.traction(fem, vm, side, (0, 0, 80)))
        self.assertLess(np.abs(U).max(), 2)


if __name__ == "__main__":
    unittest.main()
