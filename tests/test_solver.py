"""Analytical patch tests for voxel assembly, load distribution and failure."""

import unittest
from types import SimpleNamespace

import numpy as np

from fdmfem.failure import tsai_wu_lambda
from fdmfem.geometry import VoxelModel
from fdmfem.materials import Material
from fdmfem.solver import solve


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

    def test_compression_and_shear(self):
        limits = np.arange(10., 19.)
        stress = np.vstack((-np.eye(6)[:3], np.eye(6)[3:]))
        np.testing.assert_allclose(tsai_wu_lambda(stress, limits), [11, 13, 15, 16, 17, 18])


if __name__ == "__main__":
    unittest.main()
