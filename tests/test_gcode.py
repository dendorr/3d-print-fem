"""Parser, alignment, fractions and viewer payload on a small hand-written G-code."""

import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from fdmfem import gcode
from fdmfem.geometry import voxelize_mesh

CONFIG = dict(wall_loops=1, sparse_infill_density="15%", sparse_infill_pattern="grid", top_shell_layers=0,
              bottom_shell_layers=0, layer_height=0.2, outer_wall_line_width=0.4, inner_wall_line_width=0.4,
              nozzle_temperature=245, fan_min_speed=20, fan_max_speed=60, infill_direction=45,
              filament_diameter=1.75, filament_density=1.25)
PER_MM = 0.0297


def road(points):
    """G1 extrusion moves along a polyline, travelling to its first point."""
    lines = [f"G1 X{points[0][0]} Y{points[0][1]} F60000", "G1 F1200"]
    for a, b in zip(points, points[1:]):
        lines.append(f"G1 X{b[0]} Y{b[1]} E{PER_MM * np.hypot(b[0] - a[0], b[1] - a[1]):.6f}")
    return lines


def layer(z, *body):
    return ["; CHANGE_LAYER", f"; Z_HEIGHT: {z}", "; LAYER_HEIGHT: 0.2", f"G1 Z{z} F60000", *body]


SQUARE = [(100.2, 100.2), (105, 100.2), (109.8, 100.2), (109.8, 109.8), (100.2, 109.8), (100.2, 100.2)]


def sample():
    return [
        "; HEADER_BLOCK_START", "; model printing time: 1m 40s; total estimated time: 2m 0s", "; HEADER_BLOCK_END",
        "; CONFIG_BLOCK_START", *[f"; {k} = {v}" for k, v in CONFIG.items()], "; CONFIG_BLOCK_END",
        "M109 S205", "G92 E0", "G1 X10 Y20 Z0.28 F5000", "G1 X10 Y200 F1500 E15", "G1 X10.4 Y200 F5000",
        "G1 X10.4 Y20 F1500 E30", "G92 E0", "M83",
        *layer(0.2, "M106 S0", "M106 P2 S255", "M104 S245", "; FEATURE: Outer wall", "; LINE_WIDTH: 0.4",
               *road(SQUARE), "; WIPE_START", "G1 X101 Y100.2 E-.5", "; WIPE_END", "G1 E-.02", "G1 E.52",
               "; FEATURE: Sparse infill", *road([(101, 103), (109, 103)]), *road([(101, 107), (109, 107)])),
        *layer(0.3, "; FEATURE: Support", *road([(112, 100), (112, 110)])),
        *layer(0.4, "M106 S127.5", "M104 S230", "; FEATURE: Outer wall", *road(SQUARE),
               "; LAYER_HEIGHT: 0.4", "; FEATURE: Bridge", "G1 X104 Y105 F60000", "G3 X106 Y105 I1 J0 E.0933 F1200"),
        "; MACHINE_END_GCODE_START", "G1 X0 Y0 E5 F1200", "M104 S0",
    ]


def box(x, y, z):
    corners = np.array([[i, j, k] for i in (0, x) for j in (0, y) for k in (0, z)], float)
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    return np.array([corners[[q[a], q[b], q[c]]] for q in quads for a, b, c in ((0, 1, 2), (0, 2, 3))])


def decode(payload):
    return (np.frombuffer(base64.b64decode(payload["xy"]), "<f4").reshape(-1, 4),
            np.frombuffer(base64.b64decode(payload["width"]), np.uint8),
            np.frombuffer(base64.b64decode(payload["feature"]), np.uint8))


class GcodeTests(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "p.gcode"
            path.write_text("\n".join(sample()), encoding="utf-8")
            self.print = gcode.load_print(path)
        self.mesh = box(10, 10, 0.4) + [0, 0, 5]

    def test_layers_time_fan_temperature_and_mass(self):
        p = self.print
        np.testing.assert_allclose(p.layer_top, [0.2, 0.4])
        np.testing.assert_allclose(p.layer_height, [0.2, 0.2])
        self.assertAlmostEqual(p.print_time_s, 100)
        self.assertAlmostEqual(p.layer_time_s.sum(), 100)
        np.testing.assert_allclose(p.fan_pct, [0, 50])
        np.testing.assert_allclose(p.nozzle_c, [245, 230])
        grams = np.pi * 0.875**2 * 1.25 / 1000
        walls = 2 * 38.4 * PER_MM
        self.assertAlmostEqual(p.mass_g, (walls + 16 * PER_MM + 0.0933) * grams, places=5)
        self.assertAlmostEqual(p.support_g, 10 * PER_MM * grams, places=5)
        self.assertAlmostEqual(p.purge_g, 30 * grams, places=5)
        self.assertEqual(p.settings().fan_speed, 20)

    def test_align_and_toolpaths(self):
        p = self.print.align(self.mesh)
        np.testing.assert_allclose(p.bounds(), [[0, 0, 5], [10, 10, 5.4]], atol=1e-6)
        np.testing.assert_allclose(p.layer_top, [5.2, 5.4])
        payload = p.toolpaths()
        xy, width, feature = decode(payload)
        self.assertEqual(payload["features"], ["outer", "inner", "solid", "sparse", "bridge", "support"])
        self.assertEqual(payload["count"], len(xy))
        self.assertEqual([l["start"] for l in payload["layers"]], [0, payload["layers"][0]["count"]])
        self.assertEqual(sum(l["count"] for l in payload["layers"]), len(xy))
        self.assertTrue((width == 40).all())
        # The two collinear halves of the bottom edge become one road: 4 walls + 2 infill lines.
        # The support-only level at Z 0.3 belongs to the next part layer.
        self.assertEqual(payload["layers"][0]["count"], 6)
        second = payload["layers"][1]
        self.assertIn(5, feature[second["start"]:second["start"] + second["count"]].tolist())
        self.assertEqual(sorted(set(feature.tolist())), [0, 3, 4, 5])
        arc = xy[feature == 4]
        length = np.hypot(*(arc[:, 2:] - arc[:, :2]).T).sum()
        self.assertAlmostEqual(length, np.pi, delta=0.02)
        self.assertLess(arc[:, 1].min(), 4.1)  # G3 from the left passes below the centre
        coarse = p.toolpaths(max_segments=1)
        self.assertLess(coarse["count"], payload["count"])
        self.assertEqual(len(coarse["layers"]), 2)

    def test_fractions_on_anisotropic_grid(self):
        p = self.print.align(self.mesh)
        vm = voxelize_mesh(self.mesh, np.eye(3), 1.0, layer_mm=0.2)
        model = p.sliced_model(vm, p.settings(), SimpleNamespace(density=1.25))
        self.assertEqual(len(model.idx), 200)
        np.testing.assert_allclose(model.f_wall + model.f_shell + model.f_inf, 1)
        self.assertEqual(model.mass_g, p.mass_g)
        centres = vm.centers_build(model.idx)
        edge = np.minimum(centres[:, :2], 10 - centres[:, :2]).min(axis=1) < 1
        self.assertGreater(model.f_wall[edge].min(), 0.2)
        self.assertEqual(model.f_wall[~edge].max(), 0)
        np.testing.assert_allclose(np.abs(model.tdir[edge & (np.abs(centres[:, 0] - 5) < 1), 0]), 1)

    def test_rejects_wrong_input(self):
        with self.assertRaisesRegex(ValueError, "align"):
            self.print.sliced_model(None, None, None)
        small = box(4, 4, 0.4)
        self.print.align(small)
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.print.sliced_model(voxelize_mesh(small, np.eye(3), 1.0, layer_mm=0.2), self.print.settings(),
                                    SimpleNamespace(density=1.25))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "empty.gcode"
            path.write_text("G28\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No printed layers"):
                gcode.load_print(path)


if __name__ == "__main__":
    unittest.main()
