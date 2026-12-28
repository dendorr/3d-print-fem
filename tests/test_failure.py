"""Tsai-Wu against its own uniaxial limits and hand-solved prestress, averaging and fatigue."""

import unittest

import numpy as np
from scipy.special import erf

from fdmfem import fatigue
from fdmfem.failure import MODES, average, fracture_normal, is_interlayer, tsai_wu
from fdmfem.geometry import VoxelModel

#                  Xt  Xc  Yt  Yc  Zt  Zc S23 S13 S12
LIMITS = np.array([60, 70, 40, 65, 30, 55, 20, 22, 24.])


def voigt(i, value):
    s = np.zeros((1, 6))
    s[0, i] = value
    return s


class TsaiWuTests(unittest.TestCase):
    def test_uniaxial_strengths_and_modes(self):
        cases = [(0, 1, 60, 0), (0, -1, 70, 5), (1, 1, 40, 1), (1, -1, 65, 5), (2, 1, 30, 2), (2, -1, 55, 5),
                 (3, 1, 20, 3), (4, -1, 22, 3), (5, 1, 24, 4)]
        for component, sign, strength, mode in cases:
            lam, got = tsai_wu(voigt(component, sign * 2.), LIMITS)
            self.assertAlmostEqual(lam[0], strength / 2, places=9)
            self.assertEqual(got[0], mode, MODES[mode])
        self.assertEqual(list(is_interlayer(np.array([0, 2, 3, 4, 7, 9]))), [False, True, True, False, True, True])

    def test_per_row_strengths(self):
        rows = np.tile(LIMITS, (2, 1))
        rows[1, 4] = 15
        lam, _ = tsai_wu(np.repeat(voigt(2, 3.), 2, axis=0), rows)
        np.testing.assert_allclose(lam, [10, 5])
        with self.assertRaises(ValueError):
            tsai_wu(voigt(2, 1.), np.zeros(9))

    def test_prestress_by_hand(self):
        residual = voigt(2, 5.)
        self.assertAlmostEqual(tsai_wu(voigt(2, 2.), LIMITS, residual)[0][0], (30 - 5) / 2)     # up to Zt
        self.assertAlmostEqual(tsai_wu(voigt(2, -2.), LIMITS, residual)[0][0], (55 + 5) / 2)    # down to -Zc
        lam, mode = tsai_wu(voigt(2, 2.), LIMITS, voigt(2, 31.))
        self.assertEqual((lam[0], mode[0]), (0, 2))                                            # breaks unloaded
        self.assertEqual(tsai_wu(voigt(2, 0.), LIMITS, residual)[0][0], np.inf)
        # X=40, Z=20 symmetric, s33 = 10 fixed, s11 = 10 lam: lam^2/16 - lam/8 + 1/4 = 1.
        limits = np.array([40, 40, 40, 40, 20, 20, 10, 10, 10.])
        self.assertAlmostEqual(tsai_wu(voigt(0, 10.), limits, voigt(2, 10.))[0][0], 1 + np.sqrt(13))

    def test_crack_normal(self):
        road = np.array([.6, .8, 0])
        np.testing.assert_allclose(fracture_normal(2, voigt(0, 1)[0], road), [0, 0, 1])
        np.testing.assert_allclose(fracture_normal(0, voigt(0, 1)[0], road), road)
        np.testing.assert_allclose(np.abs(fracture_normal(1, voigt(1, 4)[0], road)), [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(fracture_normal(5, np.array([-3., -1, 0, 0, 0, 0]), road)[2], 0)


class AverageTests(unittest.TestCase):
    def test_window_keeps_its_size_on_anisotropic_grids(self):
        # A 1 mm thick hot slab: the average at its centre must not depend on the layer height.
        for dz, hot in ((0.2, 5), (1 / 3, 3)):
            vm = VoxelModel(np.ones((3, 3, 8 * hot + 1), bool), np.zeros(3), 1., np.eye(3), dz)
            idx = np.argwhere(vm.mask)
            centre = 4 * hot
            values = (np.abs(idx[:, 2] - centre) <= hot // 2).astype(float)
            out = average(vm, idx, values, 0.8)
            got = out[np.all(idx == [1, 1, centre], axis=1)][0]
            self.assertAlmostEqual(got, erf(.5 / (.4 * np.sqrt(2))), delta=5e-3)

    def test_uniform_field_and_excluded_cells(self):
        vm = VoxelModel(np.ones((6, 2, 2), bool), np.zeros(3), .5, np.eye(3))
        idx = np.argwhere(vm.mask)
        values = np.where(idx[:, 0] == 0, 100., 2.)
        out = average(vm, idx, values, 0.8, valid=idx[:, 0] > 0)
        np.testing.assert_allclose(out, 2.)


class FatigueTests(unittest.TestCase):
    def test_inverse(self):
        r = fatigue.allowable_ratio(5e4, 0.1, 1.0, -0.11)
        self.assertAlmostEqual(fatigue.cycles(np.array([r]), 0.1, 1.0, -0.11)[0] / 5e4, 1, places=6)

    def test_reversed_load(self):
        r = np.array([0.2])
        classic = fatigue.cycles(r, -1.0, 1.0, -0.11)[0]
        inverting = fatigue.cycles(r, -1.0, 1.0, -0.11, r_opp=r, reversing=np.array([True]))[0]
        prying = fatigue.cycles(r, -1.0, 1.0, -0.11, r_opp=r, reversing=np.array([False]))[0]
        from_zero = fatigue.cycles(r, 0.0, 1.0, -0.11)[0]
        self.assertAlmostEqual(inverting / classic, 1, places=9)
        self.assertAlmostEqual(prying / from_zero, .5, places=9)
        k = fatigue.allowable_scale(1e5, -1.0, 1.0, -0.11, r, r, np.array([False]))
        life = fatigue.cycles(k * r, -1.0, 1.0, -0.11, k * r, np.array([False]))[0]
        self.assertAlmostEqual(life / 1e5, 1, delta=5e-3)


if __name__ == "__main__":
    unittest.main()
