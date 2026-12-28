"""The whole pipeline on a synthetic block: nominal slicing, plus one Bambu Studio run when it is installed."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdmfem import __main__, analysis, bambu_cli, demo
from fdmfem.profiles import Catalog

LOW, SIZE = np.array((5.0, -3.0, 2.0)), np.array((30.0, 12.0, 6.0))
try:
    CATALOG = Catalog()
except FileNotFoundError:
    CATALOG = None


def block() -> bytes:
    c = [LOW + SIZE * (i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    records = np.zeros(12, dtype=demo._STL)
    records["vertices"] = [[c[i] for i in (q[0], q[n], q[n + 1])] for q in quads for n in (1, 2)]
    return bytes(80) + struct.pack("<I", 12) + records.tobytes()


def request(model, **changes):
    return dict(demo.demo_request(), model=str(model), quality="draft", voxel_mm=1.5,
                supports=[{"type": "face", "face": "X-"}],
                cases=[{"name": "down", "loads": [{"type": "face", "face": "X+", "force_n": [0, 0, -50]}]}]) | changes


@unittest.skipIf(CATALOG is None, "no Bambu profiles")
class AnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.model = self.dir / "block.stl"
        self.model.write_bytes(block())

    def run_nominal(self, function=analysis.run, **changes):
        with patch.object(bambu_cli, "available", return_value=False):
            return function(CATALOG, request(self.model, **changes), workdir=self.dir)

    def assert_inside(self, point):
        self.assertTrue(np.all(np.array(point) >= LOW - 1e-6) and np.all(np.array(point) <= LOW + SIZE + 1e-6), point)

    def test_run_reoriented_answers_in_cad(self):
        out = self.run_nominal(build_direction=[1, 0, 0])
        result = out["result"]
        self.assertEqual(out["slicing"], {"source": "nominal", "layers": 150})
        self.assert_inside(result["critical_point_mm"])
        self.assertGreater(result["safety_factor"], 0)
        self.assertIn("estimate", result["explanation"])

    def test_box_table_torque_hole_free_cycles(self):
        out = self.run_nominal(
            supports=[{"type": "box", "box": [[5, -3, 2], [8, 9, 8]]}, {"type": "table", "face": "Z-"}],
            cases=[{"name": "twist", "cycles": 1000, "R": -1,
                    "loads": [{"type": "torque", "face": "X+", "moment_nm": 1.0, "axis": [1, 0, 0]}]}])
        self.assertIsNotNone(out["result"]["cases"][0]["cycles_to_failure"])
        self.assertTrue(out["result"]["cases"][0]["break_load"].endswith("Nm"))

    def test_empty_infill_is_not_what_breaks(self):
        hollow = self.run_nominal(settings={"sparse_infill_density": 0.0})
        self.assertNotEqual(hollow["result"]["phase"], "infill")
        solid = self.run_nominal(settings={"sparse_infill_density": 1.0})
        self.assertGreater(solid["result"]["safety_factor"], 0.5)  # was 0.003 from phantom 5 % cells

    def test_compare_custom_material_and_cancel(self):
        record = dict(name="test", source="test", E_xy=2000, E_z=1800, sigma_xy=40, sigma_z=25)
        rows = self.run_nominal(analysis.compare, custom={"GFG00": record},
                                variants=[{"wall_loops": 2}, {"wall_loops": 4}])["rows"]
        self.assertLess(rows[0]["result"]["mass_g"], rows[1]["result"]["mass_g"])
        with patch.object(bambu_cli, "available", return_value=False), self.assertRaises(analysis.Cancelled):
            analysis.run(CATALOG, request(self.model), workdir=self.dir, cancelled=lambda: True)

    def test_optimize_returns_presets(self):
        with patch.object(analysis.optimize, "MAX_EVALUATIONS", 3):
            out = self.run_nominal(analysis.optimize_study, target=1.0)
        self.assertEqual(set(out["verified"]), {"baseline", "recommended"})
        self.assertIn("inherits", json.loads(out["presets"]["process"]))

    def test_command_line_case(self):
        case = self.dir / "case.json"
        case.write_text(json.dumps(request("block.stl")))
        output = io.StringIO()
        with patch.object(bambu_cli, "available", return_value=False), patch.object(sys, "argv", ["x", str(case)]), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            __main__.main()
        self.assertIn("safety_factor", json.loads(output.getvalue())["result"])

    @unittest.skipUnless(bambu_cli.available(), "needs Bambu Studio")
    def test_studio_slices_and_own_file(self):
        first = analysis.run(CATALOG, request(self.model), workdir=self.dir)
        self.assertEqual(first["slicing"]["source"], "bambu")
        sliced = next(self.dir.glob("slices/*/part.gcode.3mf"))
        again = analysis.run(CATALOG, request(self.model, gcode=str(sliced)), workdir=self.dir)
        self.assertEqual(again["slicing"]["source"], "file")
        self.assertAlmostEqual(again["result"]["safety_factor"], first["result"]["safety_factor"], delta=0.3)


if __name__ == "__main__":
    unittest.main()
