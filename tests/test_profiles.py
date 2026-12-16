"""Synthetic Bambu Studio profiles. No user files or network required."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdmfem.profiles import Catalog


class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "BBL").mkdir()
        self.index = {"version": "fixture"}

        def add(kind, name, **settings):
            file = name + ".json"
            items = self.index.setdefault(kind + "_list", [])
            items.append({"name": name, "sub_path": file})
            data = {"type": kind, "name": name, "instantiation": "true", **settings}
            (self.root / "BBL" / file).write_text(json.dumps(data), encoding="utf-8")

        add("machine", "base", instantiation="false", printable_height="75",
            printable_area=["0x0", "100x0", "100x80", "0x80"])
        add("machine", "P", inherits="base", bed_exclude_area=["0x0", "5x0", "5x10", "0x10"])
        add("machine", "Q", inherits="base",
            extruder_printable_area=["0x0,90x0,90x80,0x80", "10x0,100x0,100x80,10x80"])
        add("filament", "source", instantiation="false", filament_id="F",
            filament_density=["1.2"], nozzle_temperature=["200"])
        add("filament", "resin", inherits="source", instantiation="false", compatible_printers=["P"])
        add("filament", "F1", inherits="resin", nozzle_temperature=["210"])
        add("filament", "F2", inherits="source", compatible_printers=["Q"])
        add("filament", "F3", inherits="source", compatible_printers="PQ")
        add("filament", "F4", inherits="resin", compatible_prints_condition="extra condition")
        add("process", "fine", compatible_printers=["P"], layer_height="0.1")
        add("process", "coarse", compatible_printers=["Q"], layer_height="0.3")
        self.manifest = self.root / "BBL.json"
        self.manifest.write_text(json.dumps(self.index), encoding="utf-8")

    def test_inheritance_and_compatibility(self):
        catalog = Catalog(self.root)
        self.assertEqual(catalog.printers(), ["P", "Q"])
        self.assertEqual(catalog.filaments("P"), ["F1"])
        self.assertEqual(catalog.processes("P"), ["fine"])
        cfg = catalog.settings("P", "F1", "fine")
        self.assertEqual(cfg["filament_id"], "F")
        self.assertEqual(cfg["nozzle_temperature"], ["210"])
        self.assertEqual(cfg["layer_height"], "0.1")
        cfg["filament_density"][0] = "99"
        self.assertEqual(catalog.settings("P", "F1", "fine")["filament_density"], ["1.2"])
        for invalid in [("P", "F2", "fine"), ("P", "F1", "coarse"), ("base", "F1", "fine")]:
            with self.assertRaises(ValueError):
                catalog.settings(*invalid)

    def test_usable_volume(self):
        catalog = Catalog(self.manifest)
        self.assertEqual(catalog.volume("P"), (95, 80, 75))
        self.assertEqual(catalog.volume("Q"), (80, 80, 75))

    def test_invalid_inheritance(self):
        base = self.root / "BBL" / "base.json"
        data = json.loads(base.read_text(encoding="utf-8"))
        for parent in ("missing", "P"):
            base.write_text(json.dumps(dict(data, inherits=parent)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inheritance"):
                Catalog(self.root).printers()

    def test_profile_path_cannot_escape(self):
        self.index["machine_list"][0]["sub_path"] = "../BBL.json"
        self.manifest.write_text(json.dumps(self.index), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "path"):
            Catalog(self.root).printers()


if __name__ == "__main__":
    unittest.main()
