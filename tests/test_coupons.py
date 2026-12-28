"""Coupons: meshes, the bending formula against the FEM, fit round trip, statistics and bad input."""
import dataclasses
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from fdmfem import coupons
from fdmfem.coupons import G0, GEOMETRY, coupon_stl, fit, summarize
from fdmfem.geometry import load_mesh, voxelize_mesh
from fdmfem.materials import infill_C_and_strength, material_for
from fdmfem.slicer import PrintSettings, slice_model
from fdmfem.solver import solve

CONFIG = {"filament_id": "GFG00", "filament_density": 1.25}
BASIC = material_for(CONFIG)
INFILL = SimpleNamespace(sparse_infill_pattern="gyroid", sparse_infill_density=.15,
                         nozzle_temperature=255, layer_height=.2)


def triangles(kind):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "coupon.stl"
        path.write_bytes(coupon_stl(kind))
        return load_mesh(path)


def specimen(kind, flexural, modulus, e_over_g, count=3):
    """What a perfect tester would write down for a bar of this strength and modulus."""
    _, span, b, h, _ = GEOMETRY[kind]
    force = coupons.break_kg(kind, flexural)
    load = force / 2 * G0
    sag = load * span**3 / (48 * modulus * b * h**3 / 12) + load * span / (4 * 5 / 6 * modulus / e_over_g * b * h)
    return [dict(kind=kind, break_kg=force, deflection_kg=force / 2, deflection_mm=sag,
                 width_mm=b, thickness_mm=h) for _ in range(count)]


class MeshTests(unittest.TestCase):
    def test_closed_oriented_and_voxelizable(self):
        for kind, h in (("flat", 1.), ("upright", 1.), ("infill", 2.5)):
            mesh = triangles(kind)
            ids = np.unique(mesh.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
            edges = {(a, b) for tri in ids.tolist() for a, b in zip(tri, tri[1:] + tri[:1])}
            self.assertEqual(len(edges), 3 * len(ids))
            self.assertTrue(all((b, a) in edges for a, b in edges))
            volume = np.einsum("ij,ij->i", mesh[:, 0], np.cross(mesh[:, 1], mesh[:, 2])).sum() / 6
            expected = np.prod(GEOMETRY[kind][0])
            self.assertAlmostEqual(volume, expected, places=3)
            self.assertAlmostEqual(voxelize_mesh(mesh, np.eye(3), h).mask.sum() * h**3, expected)
        with self.assertRaisesRegex(ValueError, "Unknown coupon"):
            coupon_stl("round")


class BendingTests(unittest.TestCase):
    def test_solver_matches_beam_formula_and_breaks_mid_span(self):
        # Half a bar clamped on the symmetry plane, half the load pushed up at the support.
        settings = PrintSettings(20, .15, "gyroid", 3, 3, .2, .42, .45, 255, 50, 45)
        for kind, axis, across in (("flat", 0, 2), ("upright", 2, 0)):
            size, span, b, t, _ = GEOMETRY[kind]
            vm = voxelize_mesh(triangles(kind), np.eye(3), .5)
            sm = slice_model(vm, settings, BASIC)
            np.testing.assert_allclose(sm.f_wall, 1)     # 20 walls leave nothing else in the bar
            mid, cells = size[axis] / 2, len(sm.idx)
            keep = vm.centers_build(sm.idx)[:, axis] > mid
            mask = np.zeros_like(vm.mask)
            mask[tuple(sm.idx[keep].T)] = True
            half = {f.name: getattr(sm, f.name)[keep] for f in dataclasses.fields(sm)
                    if isinstance(getattr(sm, f.name), np.ndarray) and len(getattr(sm, f.name)) == cells}
            sm = dataclasses.replace(sm, vm=dataclasses.replace(vm, mask=mask), **half)
            self.assertLessEqual(len(sm.idx), 30_000)
            fixed = np.array([[-1.] * 3, np.add(size, 1)])
            loaded = fixed.copy()
            fixed[:, axis] = mid - 1e-3, mid + 1e-3
            loaded[:, axis] = mid + span / 2 - 1, mid + span / 2 + 1
            loaded[:, across] = -1e-3, 1e-3
            force = np.zeros(3)
            force[across] = 50.
            result, field = solve(sm, settings, BASIC, fixed, loaded, force.tolist(), with_field=True)

            point = result.critical_point_mm
            self.assertLess(abs(point[axis] - mid), span / 16)
            self.assertLess(point[across], t / 4)        # tension face
            values = np.array(field["cells"])
            centre = np.array(field["origin"]) + (values[:, :3] + .5) * field["spacing"]
            away = np.abs(centre[:, axis] - mid)
            fibre = np.abs(centre[:, across] - t / 2)
            gauge = (away > 8) & (away < 24) & (fibre > t / 2 - .5) & (np.abs(centre[:, 1] - b / 2) < 2)
            beam = 50. * (span / 2 - away[gauge]) * fibre[gauge] / (b * t**3 / 12)
            self.assertAlmostEqual(np.mean(values[gauge, 7] / beam), 1., delta=.03)


class FitTests(unittest.TestCase):
    def test_round_trip_and_material_file(self):
        xy, z, e_xy, e_z = 40., 25., .8 * BASIC.E_xy, .8 * BASIC.E_z
        shear = 2 * (1 + BASIC.nu13)
        ratio_xy, ratio_z, _ = coupons.flexural_ratios("GFG00")
        rows = (specimen("flat", BASIC.k_X1 * xy * ratio_xy, BASIC.k_E1 * e_xy, BASIC.k_E1 * e_xy / e_z * shear)
                + specimen("upright", z * .8 * ratio_z, e_z, shear))
        result = fit(rows, BASIC, bond=.8)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "material.json"
            path.write_text(json.dumps(result["material"]), encoding="utf-8")
            material = material_for(CONFIG, path)
        for name, value in (("sigma_xy", xy), ("sigma_z", z), ("E_xy", e_xy), ("E_z", e_z)):
            self.assertAlmostEqual(getattr(material, name), value, places=6)
            self.assertAlmostEqual(result["design_material"]["GFG00"][name], value, places=6)

        # Infill block 20 % weaker and 20 % stiffer than the model says.
        stiffness, strengths = infill_C_and_strength(material, .15, "gyroid")
        compliance = np.linalg.inv(stiffness)
        e_model = 1 / compliance[0, 0]
        rows += specimen("infill", .8 * strengths[0] * ratio_xy, 1.2 * e_model,
                         2.7 * max(1, compliance[2, 2] / compliance[0, 0]))
        result = fit(rows, BASIC, INFILL, bond=.8)
        self.assertAlmostEqual(result["infill"]["strength"]["mean"], .8, places=6)
        self.assertAlmostEqual(result["infill"]["stiffness"]["mean"], 1.2, places=6)
        row = result["material"]["GFG00"]["infill"]["gyroid"]
        table = coupons._DATABASE["infill"]["gyroid"]
        self.assertAlmostEqual(row[4], .8 * table[4])
        self.assertAlmostEqual(row[0], 1.2 * table[0])
        coupons.report(result).encode("ascii")

    def test_statistics_against_hand_values(self):
        s = summarize([10, 12, 14])
        self.assertEqual((s["n"], s["mean"], s["std"]), (3, 12, 2))
        half = 4.302653 * 2 / math.sqrt(3)
        np.testing.assert_allclose(s["ci95"], [12 - half, 12 + half], rtol=1e-6)
        self.assertAlmostEqual(s["design"], 12 - 2.919986 * 2 * math.sqrt(4 / 3), places=5)
        self.assertIsNone(summarize([5])["ci95"])

    def test_one_specimen_scatter_and_bad_break(self):
        one = fit([dict(kind="upright", break_kg=8)], BASIC)
        self.assertIsNone(one["design_material"])
        self.assertIsNone(one["properties"]["sigma_z"]["ci95"])
        self.assertEqual(one["properties"]["sigma_xy"]["source"], "not measured, estimate kept")
        self.assertTrue(any("only 1 specimen" in w for w in one["warnings"]))
        noisy = fit([dict(kind="upright", break_kg=k) for k in (6, 8, 11, 7, 10)], BASIC)
        self.assertTrue(any("scatter" in w for w in noisy["warnings"]))
        support = fit([dict(kind="upright", break_kg=8, break_offset_mm=28)], BASIC)
        self.assertIsNone(support["material"])
        self.assertTrue(any("near a support" in w for w in support["warnings"]))
        # A crack away from the strap is computed with the smaller moment there.
        low = fit([dict(kind="upright", break_kg=8, break_offset_mm=16)], BASIC)["properties"]["sigma_z"]["mean"]
        self.assertAlmostEqual(low / one["properties"]["sigma_z"]["mean"], 16 / 31)

    def test_part_correction_is_not_material_data(self):
        part = dict(kind="part", predicted_safety_factor=2, analysis_load_kg=10)
        result = fit([dict(part, break_kg=30), dict(part, break_kg=20)], BASIC)
        self.assertIsNone(result["material"])
        correction = result["part_correction"]
        self.assertAlmostEqual(correction["factor"], math.sqrt(1.5))
        spread = math.exp(12.7062047 * math.log(1.5) / 2)
        np.testing.assert_allclose(correction["ci95"], [math.sqrt(1.5) / spread, math.sqrt(1.5) * spread], rtol=1e-6)

    def test_bad_input(self):
        flat = dict(kind="flat", break_kg=12)
        bad = [([], "No measurements"), ([dict(kind="flat")], "No measurements"), ([3], "kind must be"),
               ([dict(flat, kind="tube")], "kind must be"), ([dict(flat, break_kg=-1)], "break_kg"),
               ([dict(flat, break_kg=True)], "break_kg"), ([dict(flat, break_kg=float("nan"))], "break_kg"),
               ([dict(flat, break_n=100)], "not both"), ([dict(kind="flat", break_n=12)], "impossible"),
               ([dict(flat, break_kg=120)], "impossible"), ([dict(flat, width_mm=100)], "width_mm"),
               ([dict(flat, deflection_mm=4)], "needs both"),
               ([dict(flat, deflection_mm=4, deflection_kg=12)], "smaller than"),
               ([dict(flat, deflection_mm=.2, deflection_kg=6)], "impossible"),
               ([dict(kind="infill", break_kg=5)], "infill_pattern"),
               ([dict(kind="part", break_kg=5)], "predicted_safety_factor"), ("flat", "list")]
        for rows, message in bad:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, message):
                fit(rows, BASIC)
        with self.assertRaisesRegex(ValueError, "bond"):
            fit([flat], BASIC, bond=0)
        with self.assertRaisesRegex(ValueError, "filament_id"):
            fit([flat], dataclasses.replace(BASIC, name="Other"))


class CommandTests(unittest.TestCase):
    def test_export_then_fit(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            coupons.export(folder)
            self.assertEqual({p.name for p in folder.iterdir()},
                             {"coupon_flat.stl", "coupon_upright.stl", "coupon_infill.stl",
                              "how_to.txt", "results.json"})
            (folder / "how_to.txt").read_bytes().decode("ascii")
            results = folder / "results.json"
            data = json.loads(results.read_text())
            with self.assertRaisesRegex(ValueError, "No measurements"):
                coupons.fit_file(results)
            for row, kg in zip(data["coupons"], (12, 12.4, 11.8, 12.1, 12.2)):
                row["break_kg"] = kg
            results.write_text(json.dumps(data))
            coupons.export(folder)                       # must keep what was typed in
            self.assertEqual(json.loads(results.read_text()), data)
            coupons.fit_file(results)
            for name in ("material.json", "material_design.json"):
                material_for(CONFIG, folder / name)


if __name__ == "__main__":
    unittest.main()
