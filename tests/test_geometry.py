"""Synthetic STL and 3MF inputs independent of installed printer profiles."""

import json
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fdmfem.analysis import analyze, compare
from fdmfem.materials import material_for
from fdmfem.geometry import load_mesh, rotation_to_z, voxelize_mesh
from fdmfem.slicer import PrintSettings, slice_model


class GeometryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def block(self):
        path = self.root / "block.stl"
        vertices = np.array(list(np.ndindex(2, 2, 2))) * [6, 8, 10]
        quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                 [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        lines = ["solid block"]
        for a, b, c, d in quads:
            for face in [[a, b, c], [c, d, a]]:
                lines += ["facet normal 0 0 0", "outer loop"]
                lines += [f"vertex {x} {y} {z}" for x, y, z in vertices[face]]
                lines += ["endloop", "endfacet"]
        path.write_text("\n".join(lines + ["endsolid block"]), encoding="ascii")
        return path

    def test_sliced_stl_volume_and_mass(self):
        path = self.block()
        vm = voxelize_mesh(load_mesh(path), rotation_to_z([1, 0, 0]), 1.)
        self.assertEqual(vm.mask.sum(), 480)
        settings = PrintSettings.from_bambu(dict(
            wall_loops="1", sparse_infill_density="1%", sparse_infill_pattern="grid",
            layer_height="0.2", top_shell_layers="2", bottom_shell_layers="2",
            inner_wall_line_width="0.45", outer_wall_line_width="0.42",
            nozzle_temperature=["220"], fan_min_speed=["20"], fan_max_speed=["70"],
            infill_direction="60",
        ))
        self.assertEqual(settings.sparse_infill_density, 0.01)
        material = SimpleNamespace(density=1.2, fill_solid=1.)
        part = slice_model(vm, settings, material)
        np.testing.assert_allclose(part.f_wall + part.f_shell + part.f_inf, 1.)
        self.assertEqual(part.height_mm, 6.)
        self.assertEqual(part.support_mm3, 0.)
        full = slice_model(vm, replace(settings, sparse_infill_density=1.), material)
        self.assertAlmostEqual(full.mass_g, .480 * material.density)
        self.assertLess(part.mass_g, full.mass_g)

    def test_layer_origin_and_partial_height(self):
        mesh = load_mesh(self.block()) + [0., 0., 2.341]
        grid = voxelize_mesh(mesh, np.eye(3), 1., layer_mm=.16)
        # 62.5 pitches, with the last center on the top face, covers 63 uniform layers.
        self.assertEqual(grid.mask.sum(), 6 * 8 * 63)
        self.assertAlmostEqual(grid.centers_build(np.argwhere(grid.mask))[:, 2].min(), 2.421)
        with self.assertRaisesRegex(ValueError, "too large"):
            voxelize_mesh(mesh, np.eye(3), 1., layer_mm=1e-8)

    def screening_case(self):
        config = dict(filament_id="sample", filament_density=["1.2"], wall_loops="1",
                      sparse_infill_density="15%", sparse_infill_pattern="grid",
                      layer_height="0.2", top_shell_layers="2", bottom_shell_layers="2",
                      inner_wall_line_width="0.45", outer_wall_line_width="0.42",
                      nozzle_temperature=["220"], fan_min_speed=["20"], fan_max_speed=["70"],
                      infill_direction="45")
        with self.assertRaisesRegex(ValueError, "No mechanical data"):
            material_for(config)
        data = self.root / "sample.json"
        data.write_text(json.dumps({"sample": dict(name="Test", source="Synthetic",
            E_xy=1600, E_z=1200, sigma_xy=40, sigma_z=25)}))
        catalog = SimpleNamespace(settings=lambda *args: config, volume=lambda printer: (20, 20, 20),
                                  version="test")
        args = dict(catalog=catalog, model=self.block(), printer="P", filament="F", process="S",
                    fixed="Z-", loaded="Z+", force_n=[1, 0, 0], voxel_mm=1.,
                    walls=[2], infill_pct=[30, 100], material_file=data)
        return args

    def test_fields(self):
        args = self.screening_case()
        args.update(walls=2, infill_pct=100, voxel_mm=2., target=1)
        for layers, nz in ((False, 5), (True, 50)):
            data = analyze(**args, layer_resolved=layers)
            json.dumps(data, allow_nan=False)
            self.assertEqual(data["layer_mm"], .2)
            result = data["result"]
            self.assertEqual(result["walls"], 2)
            self.assertAlmostEqual(result["mass_g"], .480 * 1.2)
            field = data["field"]
            self.assertEqual(field["spacing"], [2., 2., 10. / nz])
            cells = np.asarray(field["cells"])
            self.assertEqual(cells.shape, (3 * 4 * nz, 10))
            self.assertEqual(cells[:, 3].min(), result["safety_factor"])
            center = field["origin"] + (cells[cells[:, 3].argmin(), :3] + .5) * field["spacing"]
            np.testing.assert_allclose(center, result["critical_point_mm"])

        args.update(walls=None, infill_pct=None, layer_resolved=True)
        one = analyze(**args)["result"]
        args.update(walls=(), infill_pct=())
        report = compare(**args)
        self.assertTrue(report["layer_resolved"])
        self.assertAlmostEqual(report["candidates"][0]["safety_factor"], one["safety_factor"], places=3)

    def test_screening(self):
        args = self.screening_case()
        catalog = args["catalog"]
        report = compare(**args, target=1)
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(report["candidates"]), 6)
        self.assertEqual(report["candidates"][-1]["pattern"], "rectilinear")
        self.assertEqual(report["recommendation"], min(report["candidates"], key=lambda r: r["mass_g"]))
        args.update(force_n=[10000, 0, 0], walls=[], infill_pct=[])
        self.assertIsNone(compare(**args, target=1)["recommendation"])
        with self.assertRaisesRegex(ValueError, "exceeds"):
            compare(**dict(args, catalog=SimpleNamespace(settings=catalog.settings,
                    volume=lambda printer: (5, 5, 5))), target=1)

    def test_3mf_transform_and_units(self):
        path = self.root / "test.3mf"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("3D/3dmodel.model", """
            <model unit="centimeter" xmlns="urn:3mf" xmlns:p="urn:production">
              <resources><object id="1"><components>
                <component objectid="2" p:path="/3D/Objects/part.model"/>
              </components></object></resources>
              <build><item objectid="1" transform="0 2 0 -2 0 0 0 0 2 1 2 3"/></build>
            </model>""")
            archive.writestr("3D/Objects/part.model", """
            <model unit="centimeter"><resources><object id="2"><mesh>
              <vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/>
                <vertex x="0" y="1" z="0"/></vertices>
              <triangles><triangle v1="0" v2="1" v3="2"/></triangles>
            </mesh></object></resources></model>""")
        np.testing.assert_allclose(load_mesh(path), [[[10, 20, 30], [10, 40, 30], [-10, 20, 30]]])

    def test_invalid_inputs(self):
        path = self.root / "invalid.stl"
        path.write_bytes(b"not a mesh")
        with self.assertRaises(ValueError):
            load_mesh(path)
        with self.assertRaises(ValueError):
            rotation_to_z([0, 0, 0])
        with self.assertRaisesRegex(ValueError, "wall_loops"):
            PrintSettings.from_bambu({})
