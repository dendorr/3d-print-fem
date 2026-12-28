"""Exercise the local HTTP boundary using a synthetic mesh and a loopback socket."""
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fdmfem import analysis, bambu_cli
from fdmfem.demo import demo_stl
from fdmfem.studio import Studio
from test_analysis import CATALOG, block, request as case_request


class StudioTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.server = Studio(None, directory.name)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        Thread(target=self.server.serve_forever, args=(.01,), daemon=True).start()

    def request(self, route, data=None, status=200, **headers):
        if isinstance(data, dict):
            headers["Content-Type"] = "application/json"
            data = json.dumps(data)
        if data is not None:
            headers.setdefault("Origin", self.server.url)
        conn = HTTPConnection(*self.server.server_address, timeout=60)
        try:
            conn.request("GET" if data is None else "POST", route, data, headers)
            response = conn.getresponse()
            body = json.loads(response.read())
            self.assertEqual(response.status, status, body)
            if status != 200:
                self.assertIn("error", body)
            return body
        finally:
            conn.close()

    def test_upload_and_preview(self):
        model = self.request("/api/upload?name=part.STL", demo_stl())
        self.assertEqual(model["size"], self.request("/api/demo")["size"])
        result = self.request("/api/preview", {"model": model["model"], "voxel_mm": 2})
        self.assertEqual(result["field"]["spacing"], [2, 2, 2])
        self.assertTrue(result["field"]["cells"])
        self.request("/api/preview", {"model": "../file.stl", "voxel_mm": 2}, 400)
        self.request("/api/upload?name=part.txt", b"invalid", 400)

    def test_step_upload_and_validation(self):
        bodies = [{"closed": True}]

        def convert(args, **kwargs):
            self.assertEqual(Path(args[args.index("--in") + 1]).read_bytes(), b"STEP input")
            Path(args[args.index("--out") + 1]).write_bytes(demo_stl())
            Path(args[args.index("--json-out") + 1]).write_text(json.dumps({"bodies": bodies}))

        with patch("fdmfem.geometry.shutil.which", return_value="solidcraft-cli"), \
             patch("fdmfem.geometry.subprocess.run", side_effect=convert):
            for name in ("part.STP", "part.step"):
                model = self.request(f"/api/upload?name={name}", b"STEP input")
                result = self.request("/api/preview", {"model": model["model"], "voxel_mm": 2})
                self.assertTrue(result["field"]["cells"])
            expected = set(self.server.directory.iterdir())
            bodies.append({"closed": True})
            self.request("/api/upload?name=assembly.step", b"STEP input", 400)
            self.assertEqual(set(self.server.directory.iterdir()), expected)

    def test_http_boundaries(self):
        self.request("/api/demo", Host="example.org", status=403)
        self.request("/api/preview", {}, 403, Origin="http://example.org")
        self.request("/api/preview", b"{}", 415)
        self.request("/api/upload?name=mesh.stl", b"a", 413, **{"Content-Length": "999999999"})
        self.request("/../mechanics.json", status=404)

    def test_client_cannot_name_server_files(self):
        model = self.request("/api/demo")["model"]
        for key in ("material_file", "gcode"):
            self.request("/api/analyze", {"model": model, key: "file.json"}, 400)

    def test_progress_and_cancel_when_idle(self):
        self.assertFalse(self.request("/api/progress")["busy"])
        self.assertFalse(self.request("/api/cancel", {})["cancelled"])

class StudyOverHttpTests(unittest.TestCase):
    request = StudioTests.request

    @unittest.skipIf(CATALOG is None, "no Bambu profiles")
    def test_slice_analyze_view_and_cancel(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.server = Studio(CATALOG, directory.name)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        Thread(target=self.server.serve_forever, args=(.01,), daemon=True).start()
        token = self.request("/api/upload?name=block.stl", block())["model"]
        study = case_request(token)
        with patch.object(bambu_cli, "available", return_value=False):
            sliced = self.request("/api/slice", study)
            self.assertTrue(self.request(f"/api/surface?study={sliced['study']}")["triangles"])
            self.request(f"/api/toolpaths?study={sliced['study']}", status=400)  # nothing sliced without Studio
            self.assertTrue(self.request("/api/analyze", study)["field"]["cells"])
            rows = self.request("/api/compare", study | {"variants": [{"wall_loops": 3}]})["rows"]
            self.assertEqual(len(rows), 1)
            # Hold the calculation at its first step, so that progress and cancel meet a running one.
            reached, release, replies = Event(), Event(), []
            load = analysis._load

            def slow(*args):
                reached.set()
                release.wait(10)
                return load(*args)

            with patch.object(analysis, "_load", slow):
                worker = Thread(target=lambda: replies.append(self.request("/api/analyze", study, status=409)))
                worker.start()
                self.assertTrue(reached.wait(10))
                self.assertTrue(self.request("/api/progress")["busy"])
                self.request("/api/analyze", study, status=409)  # one at a time
                self.assertTrue(self.request("/api/cancel", {})["cancelled"])
                release.set()
                worker.join(10)
            self.assertIn("cancel", replies[0]["error"].lower())
        if bambu_cli.available():
            own = self.request("/api/slice", study)
            self.assertIn("bond", self.request(f"/api/toolpaths?study={own['study']}")["layers"][0])
            plate = next(Path(directory.name).glob("slices/*/part.gcode.3mf")).read_bytes()
            self.assertGreater(self.request(f"/api/gcode?name=a.gcode.3mf&model={token}", plate)["layers"], 0)
            self.assertEqual(self.request("/api/slice", study)["slicing"]["source"], "file")


if __name__ == "__main__":
    unittest.main()
