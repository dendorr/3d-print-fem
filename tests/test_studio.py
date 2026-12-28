"""Exercise the local HTTP boundary using a synthetic mesh and a loopback socket."""
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdmfem.demo import demo_stl
from fdmfem.studio import Studio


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
        conn = HTTPConnection(*self.server.server_address, timeout=5)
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

    def test_material_json_cannot_select_server_file(self):
        model = self.request("/api/demo")["model"]
        self.request("/api/compare", {"model": model, "material_file": "file.json"}, 400)
        self.request("/api/analyze", {"model": model, "custom": "file.json"}, 400)
        custom = {"sample": {"name": "fixture"}}

        def check(catalog, path, material_file):
            self.assertEqual(json.loads(material_file.read_text(encoding="utf-8")), custom)
            return {"success": True}

        with patch("fdmfem.analysis.analyze", side_effect=check):
            result = self.request("/api/analyze", {"model": model, "custom": custom})
            self.assertTrue(result["success"])
        self.assertFalse((self.server.directory / "material.json").exists())


if __name__ == "__main__":
    unittest.main()
