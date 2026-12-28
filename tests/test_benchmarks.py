"""Independent benchmarks: the real modules against textbook values, statics and physical trends.

expectedFailure marks a confirmed defect (measured value in the comment); remove the mark when it is fixed.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdmfem import fasteners
from fdmfem.fem import VoxelFEM, build_constraints
from fdmfem.geometry import VoxelModel, rotation_to_z, voxelize_mesh
from fdmfem.holes import Hole
from fdmfem.loads import torque, traction
from fdmfem.materials import Material, infill_C_and_strength, material_for, orthotropic_C
from fdmfem.slicer import PrintSettings, SlicedModel, slice_model
from fdmfem.solver import solve
from fdmfem.thermal import BondConditions, bond_factor, thermal_for

E, NU, S = 2000.0, 0.3, 40.0
G = E / (2 * (1 + NU))
ISOTROPIC = orthotropic_C(E, E, E, NU, NU, NU, G, G, G)


@dataclass(frozen=True)
class Isotropic(Material):
    def bead_stiffness(self):
        return ISOTROPIC

    def bead_strengths(self, interlayer=1., env=1.):
        return env * np.array([S] * 6 + [S / np.sqrt(3)] * 3)


ISO = Isotropic("iso", 1.25, E, E, S, S / 0.95, k_Sint=1 / np.sqrt(3))
PETG = material_for({"filament_id": "GFG00", "filament_density": "1.25"})


def settings(**changes):
    base = dict(wall_loops=2, sparse_infill_density=0.15, sparse_infill_pattern="grid", top_shell_layers=5,
                bottom_shell_layers=3, layer_height=0.2, outer_wall_line_width=0.42, inner_wall_line_width=0.45,
                nozzle_temperature=255, fan_speed=20, infill_direction=45)
    return PrintSettings(**base | changes)


def solid(cells, h=1.0):
    """All-wall block with roads along X."""
    vm = VoxelModel(np.ones(cells, bool), np.zeros(3), h, np.eye(3))
    idx = np.argwhere(vm.mask)
    n = len(idx)
    road = np.tile([1.0, 0, 0], (n, 1))
    return SlicedModel(vm, idx, np.ones(n), np.zeros(n), np.zeros(n), road, np.ones(n, bool), 1.0, 0.0, settings())


def end_boxes(axis, length):
    low, high = [-99.0] * 3, [99.0] * 3
    fixed, loaded = [low.copy(), high.copy()], [low.copy(), high.copy()]
    fixed[1][axis], loaded[0][axis] = 1e-6, length - 1e-6
    return fixed, loaded


def mid_safety(field, axis, start=8, stop=12):
    cells = np.array(field["cells"])
    column = field["columns"].index("safety")
    return cells[(cells[:, axis] >= start) & (cells[:, axis] < stop), column].min()


def pull(axis, force, material=PETG, residual=None):
    """20 mm bar of 4 x 4 mm in tension along `axis` (0: along the roads, 2: across the layers)."""
    cells = [4, 4, 4]
    cells[axis] = 20
    sm = solid(cells)
    if residual is not None:
        sm.residual_mpa = np.full(len(sm.idx), residual)
    load = [0.0] * 3
    load[axis] = force
    result, field = solve(sm, sm.settings, material, *end_boxes(axis, 20), load, with_field=True)
    return result, mid_safety(field, axis)


class TensionTests(unittest.TestCase):
    def test_uniform_stress_is_exact_and_along_layers_beats_across(self):
        strength = PETG.bead_strengths()
        along, across = pull(0, 160.0)[1], pull(2, 160.0)[1]
        self.assertAlmostEqual(along, strength[0] / 10, delta=0.01)
        self.assertAlmostEqual(across, strength[4] / 10, delta=0.01)
        self.assertGreater(along, across)

    def test_residual_tension_is_a_fixed_prestress(self):
        limit = PETG.bead_strengths()[4]
        self.assertAlmostEqual(pull(2, 160.0, residual=5.0)[1], (limit - 5) / 10, delta=0.01)

    def test_double_load_halves_the_factor(self):
        self.assertAlmostEqual(pull(2, 320.0)[0].safety_factor, pull(2, 160.0)[0].safety_factor / 2, places=4)


class BendingTests(unittest.TestCase):
    """40 x 4 x 4 cantilever, 20 N, 1 mm cells: sigma 75 MPa, deflection 10.08 mm."""

    @classmethod
    def setUpClass(cls):
        sm = solid((40, 4, 4))
        cls.result = solve(sm, sm.settings, ISO, *end_boxes(0, 40), [0, 0, -20.0])

    def test_deflection(self):
        theory = 20 * 40**3 / (3 * E * 4**4 / 12) + 20 * 40 / (G * 16 * 5 / 6)
        self.assertLess(abs(self.result.displacement_mm / theory - 1), 0.05)  # got -4.0 %

    def test_safety_factor_does_not_depend_on_the_cell_size(self):
        # The averaged value sits above strength/stress (0.533), as real bars do (flexural/tensile 1.4 to 1.9).
        factors = [self.result.safety_factor]
        for h, cells in ((2.0, (20, 2, 2)), (0.5, (80, 8, 8))):
            sm = solid(cells, h)
            factors.append(solve(sm, sm.settings, ISO, *end_boxes(0, 40), [0, 0, -20.0]).safety_factor)
        self.assertLess(max(factors) / min(factors), 1.08)
        self.assertTrue(1.0 < min(factors) / (S / 75) and max(factors) / (S / 75) < 1.5, factors)


class StressPatternTests(unittest.TestCase):
    @staticmethod
    def hole_factor(C, h=0.25):
        """Gross concentration factor of a 40 mm wide plate with an 8 mm hole (quarter model)."""
        n = round(20 / h)
        x = (np.arange(2 * n) + 0.5) * h
        X, Y = np.meshgrid(x, x[:n], indexing="ij")
        mask = (X**2 + Y**2 > 16)[:, :, None]
        vm = VoxelModel(mask, np.zeros(3), h, np.eye(3), 1.0)
        idx = np.argwhere(mask)
        fem = VoxelFEM(idx, (h, h, 1.0), (0, 0, 0))
        nodes = fem.node_xyz
        cons = build_constraints(directional=[(np.flatnonzero(nodes[:, a] < 1e-9), np.eye(3)[a], False)
                                              for a in range(3)])
        faces = fem.exposed_faces()
        end = faces["nodes"][(faces["axis"] == 0) & (faces["center"][:, 0] > 40 - 1e-6)]
        force = traction(fem, vm, end, (200.0, 0, 0))
        u = fem.system(fem.assemble(np.broadcast_to(C, (len(idx), 6, 6))), cons).solve(force, tol=1e-8)[0]
        return (fem.strains(u) @ C)[vm.centers_build(idx)[:, 0] < 24, 0].max() / 10

    def test_plate_with_hole(self):
        heywood = (2 + 0.8**3) / 0.8
        self.assertLess(abs(self.hole_factor(ISOTROPIC) / heywood - 1), 0.08)  # got +5.3 %

    def test_orthotropy_moves_the_factor_the_right_way(self):
        along = orthotropic_C(3000, 1000, 1000, .3, .3, .3, 600, 600, 600)
        across = orthotropic_C(1000, 3000, 1000, .1, .1, .3, 600, 600, 600)
        middle = self.hole_factor(ISOTROPIC, 0.5)
        self.assertGreater(self.hole_factor(along, 0.5), middle)
        self.assertLess(self.hole_factor(across, 0.5), middle)

    def test_square_bar_twist(self):
        mask = np.ones((40, 8, 8), bool)
        vm = VoxelModel(mask, np.zeros(3), 1.0, np.eye(3))
        idx = np.argwhere(mask)
        fem = VoxelFEM(idx, 1.0, (0, 0, 0))
        faces = fem.exposed_faces()
        end = faces["nodes"][(faces["axis"] == 0) & (faces["center"][:, 0] > 40 - 1e-6)]
        root = np.flatnonzero(fem.node_xyz[:, 0] < 1e-9)
        K = fem.assemble(np.broadcast_to(ISOTROPIC, (len(idx), 6, 6)))
        u = fem.system(K, build_constraints([(root, None)])).solve(torque(fem, vm, end, 2000.0, (1, 0, 0)))[0]
        yz = fem.node_xyz[:, 1:] - 4

        def twist(x):
            at = np.abs(fem.node_xyz[:, 0] - x) < 1e-9
            r, v = yz[at], u.reshape(-1, 3)[at, 1:]
            return np.sum(r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]) / np.sum(r**2)

        theory = 2000 * 20 / (G * 0.1406 * 8**4)
        self.assertLess(abs((twist(30) - twist(10)) / theory - 1), 0.03)  # got -1.3 %


class ScrewStaticsTests(unittest.TestCase):
    """40 x 10 x 5 plate on a 1 mm heel, one screw at x = 15, the far end pulled up with 100 N."""

    @classmethod
    def setUpClass(cls):
        x, y = np.arange(40) + 0.5, np.arange(10) + 0.5
        X, Y = np.meshgrid(x, y, indexing="ij")
        mask = np.zeros((40, 10, 6), bool)
        mask[:, :, 1:] = ((X - 15)**2 + (Y - 5)**2 > 2.5**2)[:, :, None]
        mask[0, :, 0] = True
        vm = VoxelModel(mask, np.zeros(3), 1.0, np.eye(3))
        idx = np.argwhere(mask)
        fem = VoxelFEM(idx, 1.0, (0, 0, 0))
        fixture = fasteners.build(fem, vm, [fasteners.Screw(Hole((15, 5, 3.5), (0, 0, 1), 2.5, 5, 0.0, True))],
                                  fasteners.Support((0, 0, 1)))
        system = fem.system(fem.assemble(np.broadcast_to(ISOTROPIC, (len(idx), 6, 6))), fixture.cons)
        faces = fem.exposed_faces()
        end = faces["nodes"][(faces["axis"] == 0) & (faces["center"][:, 0] > 40 - 1e-6)]
        cls.load = traction(fem, vm, end, (0, 0, 100.0))
        u = system.solve(cls.load)[0]
        cls.reaction, cls.nodes = system.reactions(u, cls.load), fem.node_xyz

    def test_equilibrium(self):
        total = self.reaction + self.load
        self.assertLess(np.abs(total.sum(0)).max(), 1e-4)
        self.assertLess(np.abs(np.cross(self.nodes, total).sum(0)).max(), 1e-2)

    def test_screw_tension_matches_lever_statics(self):
        seat = (self.nodes[:, 2] > 6 - 1e-9) & (self.reaction[:, 2] < 0)
        force = self.reaction[seat, 2]
        arm = (force * self.nodes[seat, 0]).sum() / force.sum()
        self.assertLess(abs(-force.sum() / (100 * (40 - 1) / (arm - 1)) - 1), 0.15)


class TrendTests(unittest.TestCase):
    def test_hotter_never_weaker_and_longer_layer_never_stronger(self):
        nozzle, time = np.meshgrid(np.arange(230, 271, 5.0), np.geomspace(3, 3600, 40), indexing="ij")
        for name, filament in (("PETG", "GFG00"), ("PETG", "GFG02"), ("PLA", None), ("ABS", None)):
            th = thermal_for({"filament_type": name, "filament_id": filament})
            for fan in (0, 50, 100):
                bond = bond_factor(th, BondConditions(nozzle, 70, 0, fan, 0.2, 0.45, time))
                self.assertGreaterEqual(np.diff(bond, axis=0).min(), -1e-9, (name, fan))
                self.assertLessEqual(np.diff(bond, axis=1).max(), 1e-9, (name, fan))

    def test_more_walls_never_weaker(self):
        vm = VoxelModel(np.ones((30, 8, 6), bool), np.zeros(3), 1.0, np.eye(3))
        for force in ([500.0, 0, 0], [0, 0, -50.0]):
            factors = []
            for walls in (1, 3, 5):
                s = settings(wall_loops=walls)
                factors.append(solve(slice_model(vm, s, PETG), s, PETG, *end_boxes(0, 30), force).safety_factor)
            self.assertEqual(factors, sorted(factors), force)

    def test_turning_part_load_and_build_direction_changes_nothing(self):
        mask = np.zeros((20, 8, 12), bool)
        mask[:, :, :4] = mask[:5] = True
        mask[12:, 5:, :4] = False
        fem = VoxelFEM(np.argwhere(mask), 1.0, (0, 0, 0))
        faces = fem.exposed_faces()
        quads = fem.node_xyz[faces["nodes"]]
        tris = []
        for quad, normal in zip(quads, faces["normal"]):
            a = np.eye(3)[(np.argmax(np.abs(normal)) + 1) % 3]
            d = quad - quad.mean(0)
            quad = quad[np.argsort(np.arctan2(d @ np.cross(normal, a), d @ a))]
            tris += [quad[[0, 1, 2]], quad[[0, 2, 3]]]
        tris = np.array(tris)
        results = []
        for Q in (np.eye(3), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])):
            vm = voxelize_mesh(tris @ Q.T, rotation_to_z(Q @ (0, 0, 1.0)), 1.0)
            sm = slice_model(vm, settings(), PETG)

            def box(low, high):
                corners = np.array([low, high]) @ Q.T
                return [corners.min(0).tolist(), corners.max(0).tolist()]

            out = solve(sm, settings(), PETG, box((-.01, -9, -9), (.01, 99, 99)),
                        box((19.99, -9, -9), (20.01, 99, 99)), Q @ (0, 30.0, -60.0))
            results.append((out.safety_factor, out.displacement_mm, *(Q.T @ out.critical_point_mm)))
        np.testing.assert_allclose(results[0], results[1], rtol=1e-4, atol=1e-6)

    def test_full_density_infill_is_as_strong_as_solid_plastic(self):
        # Solid +-45 layers give way ply by ply, a little below the mean of the two bead strengths (0.895).
        limits = PETG.bead_strengths()
        full = infill_C_and_strength(PETG, 1.0, "zig-zag")[1]
        self.assertGreater(full[0] / (0.5 * (limits[0] + limits[2])), 0.85)


if __name__ == "__main__":
    unittest.main()
