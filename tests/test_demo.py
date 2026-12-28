"""The built-in study: its mesh has the holes its request refers to."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdmfem import analysis, demo
from fdmfem.geometry import load_mesh
from fdmfem.holes import find_holes


class DemoTests(unittest.TestCase):
    def test_request_matches_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.stl"
            path.write_bytes(demo.demo_stl())
            triangles = load_mesh(path)
        size = triangles.reshape(-1, 3).max(0) - triangles.reshape(-1, 3).min(0)
        self.assertAlmostEqual(size[0], demo.LENGTH, places=4)
        holes = find_holes(triangles)
        request = analysis.check_request(dict(demo.demo_request(), model="demo.stl"))
        screws = [s["hole"] for s in request["supports"] if s["type"] == "screw"]
        self.assertEqual(len(screws), 2)
        self.assertTrue(all(holes[i].seat_radius for i in screws))
        self.assertFalse(holes[request["cases"][0]["loads"][0]["hole"]].seat_radius)


if __name__ == "__main__":
    unittest.main()
