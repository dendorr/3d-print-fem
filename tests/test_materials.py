"""Validation of the measured infill record of a local material file."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fdmfem import coupons, thermal
from fdmfem.materials import _DATABASE, material_for

CONFIG = {"filament_id": "X1", "filament_density": "1.27"}


def load(infill):
    record = dict(name="x", source="test", E_xy=1500, E_z=1200, sigma_xy=45, sigma_z=30, infill=infill)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "m.json")
        path.write_text(json.dumps({"X1": record}), encoding="utf-8")
        return material_for(CONFIG, path)


class InfillRecordTests(unittest.TestCase):
    def test_good_record_is_kept(self):
        self.assertEqual(load({"grid": [.5, 1] * 4}).infill["grid"], (.5, 1) * 4)

    def test_bad_records_are_rejected(self):
        for bad in ([], {"nope": [1] * 8}, {"grid": [1] * 7}, {"grid": [1] * 7 + [0]},
                    {"grid": [1] * 7 + ["1"]}, {"grid": [1] * 7 + [11]}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                load(bad)


class DatabaseTests(unittest.TestCase):
    def test_every_record_loads_and_is_one_at_coupon_conditions(self):
        self.assertEqual(set(_DATABASE["materials"]), set(thermal._DATA["filament_ids"]))
        for fid, row in _DATABASE["materials"].items():
            config = {"filament_id": fid, "filament_density": 1.2}
            with self.subTest(fid):
                material_for(config)
                th = thermal.thermal_for(config)
                self.assertAlmostEqual(th.full_healing, row["sigma_xy"] / row["sigma_z"])
                self.assertAlmostEqual(float(thermal.bond_factor(th, th.coupon)), 1.0)
                nozzle = th.coupon.nozzle_c + np.arange(-20, 21, 5)
                bond = thermal.bond_factor(th, replace(th.coupon, nozzle_c=nozzle))
                self.assertTrue(np.all(np.diff(bond) >= 0))
                self.assertLess(bond[0], bond[-1])
                self.assertLessEqual(bond[-1], th.full_healing + 1e-9)

    def test_coupon_print_and_analysis_ratio(self):
        for fid in _DATABASE["materials"]:
            config = {"filament_id": fid}
            coupon = thermal.thermal_for(config).coupon
            settings = SimpleNamespace(nozzle_temperature=coupon.nozzle_c, layer_height=.2)
            hot = SimpleNamespace(nozzle_temperature=coupon.nozzle_c + 15, layer_height=.2)
            a, b = (coupons.coupon_print(fid, s, config) for s in (settings, hot))
            with self.subTest(fid):
                self.assertTrue(0 < a["bond"] <= b["bond"])
                self.assertGreaterEqual(a["residual_per_mpa"], 0)
                self.assertGreater(a["layer_time_s"], 0)
        for kind in ("flat", "upright"):
            self.assertAlmostEqual(coupons.analysis_ratio(kind, 1.5), coupons.analysis_ratio(kind, 1) / 1.5)
            self.assertGreater(coupons.analysis_ratio(kind, 1), 1)  # stress averaged below the skin


if __name__ == "__main__":
    unittest.main()
