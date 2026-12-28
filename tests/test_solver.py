"""Analytical patch tests for voxel assembly, load distribution and failure."""

import unittest
from types import SimpleNamespace

import numpy as np

from fdmfem import solver
from fdmfem.failure import tsai_wu
from fdmfem.fasteners import Screw, Support
from fdmfem.holes import Hole
from fdmfem.geometry import VoxelModel
from fdmfem.materials import Material
from fdmfem.solver import converged, solve
from tests.test_submodel import END, HOLED, MAT, SCREWED, SET, holed, screwed, sliced


class SolverTests(unittest.TestCase):
    def setUp(self):
        # A bar aligned with CAD Y and printed along build X.
        rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        vm = VoxelModel(np.ones((12, 4, 4), dtype=bool), np.array([0, -4, 0]), 1., rotation)
        n = vm.mask.size
        self.part = SimpleNamespace(vm=vm, idx=np.argwhere(vm.mask), f_wall=np.ones(n),
                                    f_shell=np.zeros(n), f_inf=np.zeros(n),
                                    tdir=np.tile([1., 0., 0.], (n, 1)))
        self.settings = SimpleNamespace(infill_direction=45)
        self.material = Material("Test", 1., 1000., 900., 40., 25., nu12=0., nu13=0., nu23=0.)
        self.fixed = [[0, 0, 0], [4, 0, 4]]
        self.load = [[0, 12, 0], [4, 12, 4]]

    def test_uniform_tension(self):
        result = solve(self.part, self.settings, self.material, self.fixed, self.load, [0, 64, 0])
        stress = 64 / 16
        self.assertAlmostEqual(result.displacement_mm, 12 * stress / self.material.bead_stiffness()[0, 0], places=6)
        self.assertAlmostEqual(result.safety_factor, self.material.bead_strengths()[0] / stress, places=4)
        self.assertEqual(result.phase, "wall")

    def test_bonded_layer_fields(self):
        # The four 0.25 mm layers span exactly 1 mm in Z.
        self.part.vm.layer_mm = .25
        fixed = [[0, 0, 0], [4, 12, 0]]
        load = [[0, 0, 1], [4, 12, 1]]
        result, field = solve(self.part, self.settings, self.material, fixed, load, [0, 0, 96],
                              with_field=True)
        self.assertEqual(field["spacing"], [1., 1., .25])
        cells = np.array(field["cells"])
        stress = 96 / (4 * 12)
        z = (cells[:, 2] + .5) * .25
        np.testing.assert_allclose(cells[:, 3], self.material.sigma_z / stress, rtol=1e-5)
        np.testing.assert_allclose(cells[:, 6], z * stress / self.material.E_z, rtol=1e-5)
        np.testing.assert_allclose(cells[:, 7:9], stress, rtol=1e-5)
        np.testing.assert_allclose(cells[:, 9], 0, atol=1e-5)
        self.assertEqual(cells[:, 3].min(), result.safety_factor)
        self.assertAlmostEqual(result.displacement_mm, stress / self.material.E_z, places=6)

    def test_surface_selection(self):
        for box in (self.fixed, [[7, 7, 7], [8, 8, 8]], [[1, 1, 1], [0, 0, 0]]):
            with self.assertRaises(ValueError):
                solve(self.part, self.settings, self.material, self.fixed, box, [0, 64, 0])
        with self.assertRaises(ValueError):
            solve(self.part, self.settings, self.material, self.fixed, self.load, [0, 0, 0])

    def test_disconnected_mesh(self):
        self.part.vm.mask[5] = False
        with self.assertRaisesRegex(ValueError, "face-connected"):
            solve(self.part, self.settings, self.material, self.fixed, self.load, [0, 64, 0])

    def _pull_layers(self, **extra):
        for name, value in extra.items():
            setattr(self.part, name, value)
        return solve(self.part, self.settings, self.material, [[0, 0, 0], [4, 12, 0]], [[0, 0, 4], [4, 12, 4]],
                     [0, 0, 96], with_field=True)

    def test_bond_and_residual_by_hand(self):
        n, stress = len(self.part.idx), 96 / 48
        result, field = self._pull_layers()
        self.assertEqual((result.mode, result.phase), ("delamination", "wall"))
        np.testing.assert_allclose(result.crack_normal, [0, 0, 1], atol=1e-12)
        self.assertAlmostEqual(result.safety_factor, 25 / stress, places=4)
        self.assertAlmostEqual(result.interlayer_safety_factor, 25 / stress, places=4)
        self.assertEqual(len(field["cells"][0]), 14)
        self.assertEqual(field["cells"][0][11:], [1., 0., 2.])

        weak, _ = self._pull_layers(bond=np.full(n, .6))
        self.assertAlmostEqual(weak.safety_factor, .6 * 25 / stress, places=4)
        stressed, _ = self._pull_layers(residual_mpa=np.full(n, 5.))
        self.assertAlmostEqual(stressed.safety_factor, (.6 * 25 - 5) / stress, places=4)

    def test_local_infill_density(self):
        n = len(self.part.idx)
        self.part.f_wall, self.part.f_inf = np.zeros(n), np.ones(n)
        self.settings.sparse_infill_pattern = "gyroid"
        self.settings.sparse_infill_density = .5
        uniform = solve(self.part, self.settings, self.material, self.fixed, self.load, [0, 64, 0])
        self.settings.sparse_infill_density = .15
        self.part.rho_inf = np.full(n, .5)
        local = solve(self.part, self.settings, self.material, self.fixed, self.load, [0, 64, 0])
        self.assertAlmostEqual(local.safety_factor, uniform.safety_factor, places=5)
        self.assertAlmostEqual(local.displacement_mm, uniform.displacement_mm, places=6)
        self.assertEqual((local.phase, local.mode), ("infill", "infill crushing or tearing"))

    def test_cantilever_against_beam_theory(self):
        length, width, height, h, force = 40, 4, 8, 1., 20.
        vm = VoxelModel(np.ones((length, width, height), bool), np.zeros(3), h, np.eye(3))
        n = vm.mask.size
        part = SimpleNamespace(vm=vm, idx=np.argwhere(vm.mask), f_wall=np.ones(n), f_shell=np.zeros(n),
                               f_inf=np.zeros(n), tdir=np.tile([1., 0., 0.], (n, 1)))
        result, field = solve(part, self.settings, self.material, [[0, 0, 0], [0, width, height]],
                              [[length, 0, 0], [length, width, height]], [0, 0, -force], with_field=True)
        C = np.linalg.inv(self.material.bead_stiffness())
        E, G, inertia = 1 / C[0, 0], 1 / C[4, 4], width * height**3 / 12
        deflection = force * length**3 / (3 * E * inertia) + force * length / (G * width * height * 5 / 6)
        self.assertAlmostEqual(result.displacement_mm / deflection, 1, delta=.04)
        cells = np.array(field["cells"])
        mid = (cells[:, 0] == length // 2) & (cells[:, 2] == height - 1)
        bending = force * (length - (length // 2 + .5)) * (height / 2 - h / 2) / inertia
        self.assertAlmostEqual(cells[mid, 7].mean() / bending, 1, delta=.03)
        # The reported factor sits one cell in from the clamp: never below the root's beam value.
        root = self.material.bead_strengths()[0] / (force * length * (height / 2) / inertia)
        self.assertTrue(1. <= result.safety_factor / root <= 1.3, result.safety_factor / root)
        self.assertLess(result.critical_point_mm[0], 3)
        self.assertEqual(result.mode, "road break")

    def test_convergence_helper(self):
        self.assertEqual(converged([4.2, 4.0]), dict(estimate=4.0, spread_pct=5.000000000000004, reliable=True))
        self.assertFalse(converged([7.0, 4.0])["reliable"])
        with self.assertRaises(ValueError):
            converged([4.0])

    def test_compression_and_shear(self):
        limits = np.arange(10., 19.)
        stress = np.vstack((-np.eye(6)[:3], np.eye(6)[3:]))
        np.testing.assert_allclose(tsai_wu(stress, limits)[0], [11, 13, 15, 16, 17, 18])


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sm = sliced(screwed, SCREWED, 2.)
        cls.base = solver.Supports(boxes=([[0, 0, 0], [0, 20, 4]],))

    def run_cases(self, *cases, **extra):
        return solver.study(self.sm, SET, MAT, self.base, list(cases), **extra)

    def up(self, name="up", force=10, **extra):
        return solver.Case(name, [solver.FaceLoad(END, (0, 0, force))], **extra)

    def test_clamped_holed_plate_solves_at_1mm(self):
        # pyamg's block Gauss-Seidel made CG diverge on exactly this matrix.
        out = solver.study(sliced(screwed, SCREWED, 1.), SET, MAT, self.base, [self.up()])
        self.assertGreater(out.cases[0].safety_factor, 1)

    def test_case_order_and_warm_start_change_nothing(self):
        a = self.run_cases(self.up(), self.up("half", 5))
        b = self.run_cases(self.up("half", 5), self.up(), warm=a.warm)
        self.assertAlmostEqual(a.cases[0].safety_factor, b.cases[1].safety_factor, places=4)
        self.assertAlmostEqual(a.cases[1].safety_factor, 2 * a.cases[0].safety_factor, places=4)
        self.assertEqual((a.governing, b.governing), (0, 1))

    def test_contact_guessed_from_a_coarser_mesh_changes_nothing(self):
        held = solver.Supports(screws=(Screw(Hole((12, 10, 2), (0, 0, 1), 2.25, 4., 0, True), 8),),
                               table=Support((0, 0, 1)))
        coarse = solver.study(self.sm, SET, MAT, held, [self.up()])
        fine = sliced(screwed, SCREWED, 4 / 3)
        cold = solver.study(fine, SET, MAT, held, [self.up()]).cases[0]
        warm = solver.study(fine, SET, MAT, held, [self.up()], warm=coarse.warm).cases[0]
        self.assertAlmostEqual(cold.safety_factor / warm.safety_factor, 1, places=3)
        self.assertAlmostEqual(cold.displacement_mm / warm.displacement_mm, 1, places=4)

    def test_fully_reversed_fatigue_is_shorter_than_pulsating(self):
        a, b = self.run_cases(self.up("pulse", cycles=1e5), self.up("reverse", cycles=1e5, R=-1.)).cases
        self.assertLess(b.cycles_to_failure, a.cycles_to_failure)
        self.assertLess(b.fatigue_scale, a.fatigue_scale)
        self.assertLessEqual(b.safety_factor, a.safety_factor * (1 + 1e-6))

    def test_bearing_and_torque_scale_with_the_load(self):
        hole = Hole((12, 10, 2), (0, 0, 1), 2.25, 4., 0, True)
        support = solver.Supports(boxes=([[60, 0, 0], [60, 20, 4]],))
        for make in (lambda k: solver.HoleLoad(hole, (-20 * k, 0, 0)),
                     lambda k: solver.TorqueLoad([[0, 0, 0], [0, 20, 4]], 500 * k, (1, 0, 0))):
            a, b = solver.study(self.sm, SET, MAT, support,
                                [solver.Case("1", [make(1)]), solver.Case("2", [make(2)])]).cases
            self.assertAlmostEqual(a.safety_factor / b.safety_factor, 2, places=4)

    def test_loaded_face_on_sparse_infill_is_a_warning_not_the_weak_point(self):
        sm = sliced(holed, HOLED, 1.)
        out = solver.study(sm, SET, MAT, solver.Supports(boxes=([[0, 0, 0], [0, 24, 4]],)),
                           [solver.Case("pull", [solver.FaceLoad([[40, 0, 0], [40, 24, 4]], (500, 0, 0))])])
        self.assertLess(out.cases[0].critical_point_mm[0], 40 - solver.PATCH_MM[0])

    def test_residual_above_weld_strength_is_explained(self):
        sm = sliced(screwed, SCREWED, 2.)
        sm.residual_mpa = np.full(len(sm.idx), 60.)
        out = solver.study(sm, SET, MAT, self.base, [self.up()])
        self.assertTrue(any("Residual print stress" in w for w in out.warnings), out.warnings)


if __name__ == "__main__":
    unittest.main()
