"""End to end with the installed Bambu Studio: slice synthetic parts and check the parsed result."""

import base64
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
import zipfile

import numpy as np

from fdmfem import bambu_cli, gcode
from fdmfem.demo import demo_stl
from fdmfem.geometry import read_stl, voxelize_mesh
from fdmfem.materials import material_for
from fdmfem.profiles import Catalog

PRINTER = "Bambu Lab H2S 0.4 nozzle"
FILAMENT = "Bambu PETG Basic @BBL H2S"
PROCESS = "0.20mm Standard @BBL H2S"
LINE = 0.5


def cells(solid, size):
    """Closed triangle mesh of a boolean cell grid."""
    padded = np.pad(solid, 1)
    occupied = np.argwhere(solid)
    facets = []
    for axis in range(3):
        a, b, c = np.roll(np.eye(3), -axis, axis=0)
        for side in (-1, 1):
            exposed = ~padded[tuple((occupied + 1 + side * a.astype(int)).T)]
            corners = occupied[exposed] + max(side, 0) * a
            for v, w in ((b, b + c), (b + c, c)):
                if side < 0:
                    v, w = w, v
                facets.append(np.stack((corners, corners + v, corners + w), axis=1))
    return np.concatenate(facets) * size


def tunnel_cube():
    """60 mm cube with a 40 mm square tunnel: walls, bridged roof and sparse core."""
    grid = np.ones((6, 6, 6), bool)
    grid[:, 1:5, 1:5] = False
    return cells(grid, 10.0)


def read_config(path):
    text = zipfile.ZipFile(path).read("Metadata/plate_1.gcode").decode()
    block = text.split("; CONFIG_BLOCK_START")[1].split("; CONFIG_BLOCK_END")[0]
    return dict(re.findall(r"^; (\w+) = (.*?)\r?$", block, re.M))


@unittest.skipUnless(bambu_cli.available(), "Bambu Studio is not installed")
class BambuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = Catalog().settings(PRINTER, FILAMENT, PROCESS)
        cls.directory = TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def slice(self, mesh, overrides=None):
        return bambu_cli.slice_part(mesh, self.config, self.directory.name, overrides)

    def check(self, path, mesh, voxel):
        printed = gcode.load_print(path).align(mesh)
        header = printed.header
        weight = float(header["total filament weight [g]"])
        extruded = printed.mass_g + printed.support_g + printed.other_g + printed.purge_g
        self.assertAlmostEqual(extruded / weight, 1, delta=0.01)
        self.assertEqual(len(printed.layer_top), int(header["total layer number"]))
        model_time = header["model printing time"].split(";")[0]
        seconds = sum(int(n) * dict(d=86400, h=3600, m=60, s=1)[u]
                      for n, u in re.findall(r"(\d+)([dhms])", model_time))
        self.assertAlmostEqual(printed.layer_time_s.sum() / seconds, 1, delta=0.02)
        points = mesh.reshape(-1, 3)
        np.testing.assert_allclose(printed.bounds(), [points.min(0), points.max(0)], atol=LINE)

        vm = voxelize_mesh(mesh, np.eye(3), voxel)
        material = material_for(self.config)
        model = printed.sliced_model(vm, printed.settings(), material)
        np.testing.assert_allclose(model.f_wall + model.f_shell + model.f_inf, 1)
        self.assertEqual(model.mass_g, printed.mass_g)
        # Fractions times the in-part cell volume must give back the extruded mass.
        flow = float(printed.config["filament_flow_ratio"].split(",")[0])
        inside = gcode._occupancy(mesh, vm)[vm.mask] * math.prod(vm.spacing) * flow
        rebuilt = ((model.f_wall + model.f_shell + model.f_inf * model.rho_inf) * inside).sum()
        self.assertAlmostEqual(rebuilt * material.density / 1000 / printed.mass_g, 1, delta=0.08)

        payload = printed.toolpaths()
        xy = np.frombuffer(base64.b64decode(payload["xy"]), "<f4").reshape(-1, 4)
        self.assertEqual(payload["count"], len(xy))
        self.assertEqual(len(payload["layers"]), len(printed.layer_top))
        seg = printed._seg
        drawn = seg["role"] < gcode.OTHER
        raw = np.hypot(seg["x1"] - seg["x0"], seg["y1"] - seg["y0"])[drawn].sum()
        for limit in (600_000, 1):
            simple = np.frombuffer(base64.b64decode(printed.toolpaths(limit)["xy"]), "<f4").reshape(-1, 4)
            self.assertAlmostEqual(np.hypot(*(simple[:, 2:] - simple[:, :2]).T).sum() / raw, 1, delta=0.01)
        return printed

    def test_demo_part(self):
        source = Path(self.directory.name) / "demo.stl"
        source.write_bytes(demo_stl())
        mesh = read_stl(source)
        path = self.slice(mesh)
        printed = self.check(path, mesh, 1.0)
        self.assertAlmostEqual(printed.nozzle_c.max(), 245)
        stamp = path.stat().st_mtime_ns
        self.assertEqual(self.slice(mesh), path)
        self.assertEqual(path.stat().st_mtime_ns, stamp)

    def test_overrides_take_effect(self):
        mesh = tunnel_cube()
        path = self.slice(mesh, dict(wall_loops=4, sparse_infill_density=40, nozzle_temperature=230,
                                     enable_support=True))
        config = read_config(path)
        self.assertEqual(config["wall_loops"], "4")
        self.assertEqual(config["sparse_infill_density"].rstrip("%"), "40")
        self.assertEqual(config["nozzle_temperature"], "230")
        self.assertEqual(config["enable_support"], "1")
        printed = self.check(path, mesh, 2.0)
        self.assertGreater(printed.support_g, 0)
        self.assertAlmostEqual(printed.nozzle_c[-1], 230)

    def test_part_is_not_rotated(self):
        angle = math.radians(30)
        turn = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        mesh = cells(np.ones((8, 1, 1), bool), 5.0) @ turn.T
        printed = gcode.load_print(self.slice(mesh))
        points = mesh.reshape(-1, 3)
        np.testing.assert_allclose(np.ptp(printed.bounds(), axis=0), np.ptp(points, axis=0), atol=LINE)

    def test_bambu_error_is_reported(self):
        with self.assertRaisesRegex(ValueError, "Bambu Studio: "):
            self.slice(cells(np.ones((40, 1, 1), bool), 10.0))


if __name__ == "__main__":
    unittest.main()
