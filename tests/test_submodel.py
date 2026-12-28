"""Submodel boxes on synthetic screwed and holed plates; also the helpers test_solver borrows."""
import unittest

import numpy as np

from fdmfem import solver
from fdmfem.fasteners import Screw, Support
from fdmfem.geometry import VoxelModel
from fdmfem.holes import Hole
from fdmfem.materials import Material
from fdmfem.slicer import PrintSettings, slice_model

MAT = Material("Test PETG", 1.27, 1460, 1120, 48, 39)
SET = PrintSettings(wall_loops=3, sparse_infill_density=0.25, sparse_infill_pattern="grid", top_shell_layers=5,
                    bottom_shell_layers=4, layer_height=0.2, outer_wall_line_width=0.42, inner_wall_line_width=0.45,
                    nozzle_temperature=250, fan_speed=30, infill_direction=45)


def sliced(inside, hi, h, window=None):
    """Grid anchored at the part's low corner (0,0,0), so every spacing shares the faces."""
    lo, hi = np.zeros(3), np.array(hi, float)
    a, b = (lo, hi) if window is None else (np.maximum(lo, window[0]), np.minimum(hi, window[1]))
    i0, i1 = np.floor(a / h).astype(int) - 2, np.ceil(b / h).astype(int) + 2
    X, Y, Z = np.meshgrid(*[(np.arange(i0[k], i1[k]) + .5) * h for k in range(3)], indexing="ij")
    return slice_model(VoxelModel(inside(X, Y, Z), i0 * h, h, np.eye(3)), SET, MAT)


def refiner(inside, hi, h):
    return lambda box, spacing: sliced(inside, hi, h, box)


def plate(size, hole, radius):
    return lambda X, Y, Z: ((X > 0) & (X < size[0]) & (Y > 0) & (Y < size[1]) & (Z > 0) & (Z < size[2])
                            & ((X - hole[0])**2 + (Y - hole[1])**2 > radius**2))


SCREWED = (60, 20, 4)
screwed = plate(SCREWED, (12, 10), 2.25)
END = [[60, 0, 0], [60, 20, 4]]
HOLED = (40, 24, 4)
holed = plate(HOLED, (20, 12), 3)


class SubmodelTests(unittest.TestCase):
    def test_equal_spacing_reproduces_the_global_model(self):
        support = solver.Supports(screws=(Screw(Hole((12, 10, 2), (0, 0, 1), 2.25, 4., 0, True), 8),),
                                  table=Support((0, 0, 1)))
        cases = [solver.Case("up", [solver.FaceLoad(END, (0, 0, 10))])]
        sm = sliced(screwed, SCREWED, 1.)
        a = solver.study(sm, SET, MAT, support, cases)
        b = solver.study(sm, SET, MAT, support, cases, refine=refiner(screwed, SCREWED, 1.))
        self.assertTrue(any("refined" in line for line in b.info), b.info + b.warnings)
        self.assertAlmostEqual(b.cases[0].safety_factor / a.cases[0].safety_factor, 1, places=5)

    def test_plate_with_hole_against_the_refined_box(self):
        support = solver.Supports(boxes=([[0, 0, 0], [0, 24, 4]],))
        cases = [solver.Case("pull", [solver.FaceLoad([[40, 0, 0], [40, 24, 4]], (500, 0, 0))])]
        sm = sliced(holed, HOLED, 1.)
        a = solver.study(sm, SET, MAT, support, cases)
        b = solver.study(sm, SET, MAT, support, cases, refine=refiner(holed, HOLED, .5))
        self.assertTrue(any("refined" in line for line in b.info), b.info + b.warnings)
        self.assertLess(abs(b.cases[0].safety_factor / a.cases[0].safety_factor - 1), .25)


if __name__ == "__main__":
    unittest.main()
