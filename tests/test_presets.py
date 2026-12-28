"""Preset content, and a real slice showing that Bambu Studio applies the generated values."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
import zipfile

from fdmfem.demo import demo_stl
from fdmfem.presets import changes, filament_json, process_json
from fdmfem.profiles import Catalog
from fdmfem.slicer import PrintSettings

STUDIO = Path("C:/Program Files/Bambu Studio/bambu-studio.exe")
PRINTER = "Bambu Lab H2S 0.4 nozzle"
FILAMENT = "Bambu PETG Basic @BBL H2S"
PROCESS = "0.20mm Standard @BBL H2S"
CONFIG = {
    "print_settings_id": PROCESS, "filament_settings_id": FILAMENT, "wall_loops": "2",
    "sparse_infill_density": "15%", "sparse_infill_pattern": "grid", "top_shell_layers": "5",
    "bottom_shell_layers": "3", "layer_height": "0.2", "outer_wall_line_width": "0.42",
    "inner_wall_line_width": "0.45", "infill_direction": "45", "top_shell_thickness": "1",
    "bottom_shell_thickness": "0", "nozzle_temperature": ["245", "245", "245"], "fan_min_speed": ["20"],
    "fan_max_speed": ["60"], "overhang_fan_speed": ["50"],
}
BASE = PrintSettings.from_bambu(CONFIG)


class PresetTest(unittest.TestCase):
    def test_fan_keys(self):
        self.assertEqual(changes(BASE, replace(BASE, fan_speed=40.0), CONFIG)[1], {"fan_min_speed": ["40"]})
        self.assertEqual(changes(BASE, replace(BASE, fan_speed=80.0), CONFIG)[1],
                         {"fan_min_speed": ["80"], "fan_max_speed": ["80"]})
        old = asdict(BASE) | {"fan_max_speed": 60.0}
        self.assertEqual(changes(old, old | {"fan_max_speed": 30.0}, CONFIG), ({}, {"fan_max_speed": ["30"]}))

    def test_only_changed_keys(self):
        self.assertEqual(changes(BASE, BASE, CONFIG), ({}, {}))
        best = replace(BASE, wall_loops=4, sparse_infill_density=0.4, nozzle_temperature=260.0, fan_speed=30.0,
                       build_direction=(1.0, 0.0, 0.0))
        process, filament = changes(BASE, best, CONFIG)
        self.assertEqual(process, {"wall_loops": "4", "sparse_infill_density": "40%"})
        self.assertEqual(filament, {"nozzle_temperature": ["260"] * 3, "fan_min_speed": ["30"]})

    def test_preset_headers(self):
        process = json.loads(process_json(CONFIG, {"wall_loops": "4"}, version="02.08.00.06"))
        self.assertEqual(process, {
            "from": "User", "inherits": PROCESS, "is_custom_defined": "0", "name": f"{PROCESS} - 3D Print FEM",
            "print_settings_id": f"{PROCESS} - 3D Print FEM", "version": "2.8.0.6", "wall_loops": "4"})
        filament = json.loads(filament_json(CONFIG, {"nozzle_temperature": ["260"] * 3}, "Hot"))
        self.assertEqual((filament["inherits"], filament["filament_settings_id"]), (FILAMENT, ["Hot"]))


@unittest.skipUnless(STUDIO.is_file(), "Bambu Studio is not installed")
class StudioSliceTest(unittest.TestCase):
    def test_studio_applies_the_generated_values(self):
        catalog = Catalog()
        config = catalog.settings(PRINTER, FILAMENT, PROCESS)
        base = PrintSettings.from_bambu(config)
        best = replace(base, wall_loops=4, sparse_infill_density=1.0, sparse_infill_pattern="zig-zag",
                       top_shell_layers=6, layer_height=0.16, inner_wall_line_width=0.52,
                       nozzle_temperature=260.0, fan_speed=30.0)
        process, filament = changes(base, best, config)
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "part.stl").write_bytes(demo_stl())
            # The CLI does not follow "inherits": resolve the parent here, as Studio's import dialog would.
            generated = {"process": process_json(config, process, version=catalog.version),
                         "filament": filament_json(config, filament, version=catalog.version),
                         "machine": "{}"}
            parents = {"process": catalog._presets("process")[PROCESS],
                       "filament": catalog._presets("filament")[FILAMENT],
                       "machine": catalog._machine(PRINTER)}
            for kind, text in generated.items():
                data = parents[kind] | json.loads(text) | {"type": kind, "from": "system"}
                data.pop("inherits", None)
                (folder / f"{kind}.json").write_text(json.dumps(data), encoding="utf-8")
            subprocess.run(
                [str(STUDIO), "--load-settings", f"{folder / 'machine.json'};{folder / 'process.json'}",
                 "--load-filaments", str(folder / "filament.json"), "--curr-bed-type", "Textured PEI Plate",
                 "--slice", "0", "--arrange", "1", "--export-3mf", "out.gcode.3mf", "--outputdir", str(folder),
                 str(folder / "part.stl")], capture_output=True, timeout=55)
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["return_code"], 0, result.get("error_string"))
            with zipfile.ZipFile(folder / "out.gcode.3mf") as package:
                gcode = package.read("Metadata/plate_1.gcode").decode("utf-8", "replace")
        block = gcode.split("; CONFIG_BLOCK_START")[1].split("; CONFIG_BLOCK_END")[0]
        applied = dict(line[2:].split(" = ", 1) for line in block.splitlines() if " = " in line)
        for key, value in (process | filament).items():
            wanted = value[0] if isinstance(value, list) else value
            self.assertEqual(applied[key].split(",")[0], wanted, key)
        for key in ("overhang_fan_speed", "fan_max_speed"):
            self.assertEqual(applied[key], config[key][0], key)
        self.assertIn(f"M109 S{best.nozzle_temperature:g}", gcode.replace("M104 S", "M109 S"))
        print("\nStudio applied:", {key: applied[key] for key in (process | filament)})


if __name__ == "__main__":
    unittest.main()
