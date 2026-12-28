"""Thermal model: trends, limits and agreement with published measurements. Synthetic inputs only."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fdmfem import thermal
from fdmfem.slicer import PrintSettings

PETG = thermal.thermal_for({"filament_id": ["GFG00"]})
ABS = thermal.thermal_for({"filament_type": ["ABS"]})
PLA = thermal.thermal_for({"filament_type": "PLA"})
CFG = {"filament_max_volumetric_speed": ["18"], "outer_wall_speed": ["200"], "inner_wall_speed": ["300"],
       "sparse_infill_speed": ["350"], "internal_solid_infill_speed": ["250"], "slow_down_for_layer_cooling": ["1"],
       "slow_down_layer_time": ["12"], "slow_down_min_speed": ["10"], "fan_cooling_layer_time": ["30"],
       "fan_min_speed": ["20"], "fan_max_speed": ["60"], "close_fan_the_first_x_layers": ["3"]}


def cond(**kw):
    base = dict(nozzle_c=245, bed_c=70, chamber_c=0, fan_pct=30, layer_height_mm=0.2, line_width_mm=0.42,
                layer_time_s=20)
    return thermal.BondConditions(**(base | kw))


class ThermalTests(unittest.TestCase):
    def test_material_selection(self):
        for fid, name in (("GFG00", "PETG Basic"), ("GFG02", "PETG HF"), ("GFG50", "PETG-CF")):
            self.assertEqual(thermal.thermal_for({"filament_id": fid, "filament_type": "PETG"}).name, name)
        self.assertEqual(thermal.thermal_for({"filament_type": "PLA-CF"}).name, "PLA")
        self.assertEqual(thermal.thermal_for({"filament_ids": "GFG02;GFG00", "filament_type": "PETG"}).name, "PETG HF")
        for bad in ({}, {"filament_type": "TPU"}):
            with self.assertRaises(ValueError):
                thermal.thermal_for(bad)

    def test_coupon_conditions_give_one(self):
        configs = [{"filament_id": i} for i in thermal._DATA["filament_ids"]]
        for config in configs + [{"filament_type": t} for t in ("PLA", "ABS", "ASA")]:
            th = thermal.thermal_for(config)
            name = th.name
            self.assertAlmostEqual(float(thermal.bond_factor(th, th.coupon)), 1.0, msg=name)

    def test_bond_trends(self):
        f = lambda **kw: np.asarray(thermal.bond_factor(PETG, cond(**kw)))
        self.assertTrue(np.all(np.diff(f(nozzle_c=np.arange(220, 275, 5))) > 0))
        self.assertTrue(np.all(np.diff(f(fan_pct=np.arange(0, 101, 20))) < 0))
        self.assertTrue(np.all(np.diff(f(layer_time_s=np.array([5, 12, 30, 90, 300]))) < 0))
        self.assertTrue(np.all(np.diff(f(z_mm=np.array([5, 15, 30, 80]))) <= 0))  # warmer near the bed
        self.assertGreater(f(z_mm=5), f(z_mm=80))
        self.assertTrue(np.all(np.diff(f(chamber_c=np.array([0, 45, 60]))) > 0))

    def test_bond_limits(self):
        hot = float(thermal.bond_factor(PETG, cond(nozzle_c=320, layer_time_s=1)))
        self.assertAlmostEqual(hot, PETG.full_healing)  # same bead as the coupon, so contact ratio is 1
        self.assertEqual(float(thermal.bond_factor(PETG, cond(nozzle_c=PETG.tg_c, layer_time_s=600))), 0.0)
        d = thermal.healing_degree(PETG, cond(nozzle_c=np.array([60, 200, 320]), layer_time_s=1))
        self.assertTrue(np.all((d >= 0) & (d <= 1)))

    def test_vector_equals_scalar(self):
        nozzle, time = np.array([230., 245., 260.]), np.array([12., 40., 90.])
        bond = thermal.bond_factor(PETG, cond(nozzle_c=nozzle, layer_time_s=time))
        res = thermal.residual_stress(PETG, cond(nozzle_c=nozzle, layer_time_s=time), 1460, 0.4)
        self.assertEqual(bond.shape, (3,))
        for i in range(3):
            one = cond(nozzle_c=nozzle[i], layer_time_s=time[i])
            self.assertAlmostEqual(bond[i], float(thermal.bond_factor(PETG, one)))
            self.assertAlmostEqual(res[i], float(thermal.residual_stress(PETG, one, 1460, 0.4)))
        self.assertEqual(np.ndim(thermal.bond_factor(PETG, cond())), 0)

    def test_substrate_temperature(self):
        ends = thermal.substrate_temperature(PETG, cond(layer_time_s=np.array([1e-3, 1e6])))
        self.assertAlmostEqual(ends[0], 245, delta=1)
        self.assertAlmostEqual(ends[1], PETG.ambient_c, delta=1)
        # Lambiase et al. 2024, PLA, IR: 51.1 C after 21 s, 42.2 C after 105 s (bed 60, height unknown: 10 mm).
        pla = cond(nozzle_c=210, bed_c=60, fan_pct=100, line_width_mm=0.5, z_mm=10,
                   layer_time_s=np.array([21., 105.]))
        np.testing.assert_allclose(thermal.substrate_temperature(PLA, pla), [51.1, 42.2], atol=6)

    def test_layer_time_loss_against_published_pla(self):
        # Lambiase et al. 2024, upright PLA: 25 / 21.5 / 21 MPa at 21 / 63 / 105 s.
        c = cond(nozzle_c=210, bed_c=60, fan_pct=100, line_width_mm=0.5, z_mm=10,
                 layer_time_s=np.array([21., 63., 105.]))
        measured = thermal.healing_degree(PLA, c, substrate_c=np.array([51.1, 45.3, 42.2]))
        np.testing.assert_allclose(measured / measured[0], [1, 21.5 / 25, 21 / 25], atol=0.05)
        # With the modelled substrate the loss is under-predicted (about half): keep it on the right side.
        model = thermal.healing_degree(PLA, c)
        self.assertTrue(0.84 < model[2] / model[0] < 0.97)

    def test_substrate_effect_against_published_petg(self):
        # Large-format PETG, previous layer at 70 vs 130 C: 24.0 +- 6.2 vs 31.9 MPa (bead 10 x 2 mm).
        bead = cond(nozzle_c=230, fan_pct=0, layer_height_mm=2.0, line_width_mm=10.0, layer_time_s=120)
        d = thermal.healing_degree(replace(PETG, tg_c=71.8), bead, substrate_c=np.array([70., 130.]))
        self.assertTrue((24.0 - 6.2) / 31.9 < d[0] / d[1] < (24.0 + 6.2) / 31.9)
        self.assertTrue(1e-4 <= PETG.weld_time_s <= 0.1)  # Seppala et al. 2017, equivalent weld times

    def test_residual_stress(self):
        f = lambda th=PETG, E=1460, rho=1.0, **kw: thermal.residual_stress(th, cond(**kw), E, rho)
        self.assertAlmostEqual(float(f(rho=0.25)) * 4, float(f()))
        self.assertGreater(float(f(E=1810)), float(f()))
        self.assertTrue(np.all(np.diff(f(layer_time_s=np.array([3, 12, 40, 200]))) > 0))
        self.assertLess(float(f(chamber_c=50)), float(f()))
        self.assertEqual(float(f(chamber_c=80)), 0.0)
        # Casavola et al. 2017, ABS hole drilling: up to about 6 MPa.
        abs_solid = float(f(ABS, 2200, layer_time_s=90, nozzle_c=260))
        self.assertTrue(3 < abs_solid < 6.5, abs_solid)
        self.assertLess(float(f(layer_time_s=90)), abs_solid / 3)

    def test_delamination(self):
        def risk(th=PETG, rho=0.25, side=100, height=30, bond=1.0, E=1460, **kw):
            return thermal.delamination_risk(th, cond(layer_time_s=40, **kw), E, rho, (side, 0.6 * side), height, bond)

        base = risk()["energy_ratio"]
        self.assertAlmostEqual(risk(rho=1.0)["energy_ratio"], 4 * base)
        self.assertGreater(risk(side=200)["energy_ratio"], base)
        self.assertGreater(risk(height=60)["energy_ratio"], base)
        self.assertAlmostEqual(risk(bond=0.5)["energy_ratio"], 4 * base)
        self.assertEqual(risk(bond=np.array([1.0, 0.5]))["energy_ratio"], risk(bond=0.5)["energy_ratio"])
        self.assertEqual(risk()["level"], "low")
        self.assertIn("dense infill", risk(rho=1.0)["drivers"])
        self.assertNotIn("dense infill", risk()["drivers"])
        self.assertIn("low nozzle temperature", risk(nozzle_c=225)["drivers"])
        weld = float(thermal.bond_factor(ABS, cond(layer_time_s=40, nozzle_c=230)))
        big = risk(ABS, rho=1.0, side=300, height=90, E=2200, nozzle_c=230, bond=weld)
        self.assertEqual(big["level"], "high")
        self.assertEqual(risk(ABS, rho=1.0, side=300, height=90, E=2200, chamber_c=100)["energy_ratio"], 0.0)
        layers = thermal.delamination_risk(PETG, cond(layer_time_s=np.array([12., 90.]), fan_pct=np.array([0., 60.])),
                                           1460, 0.3, 100, 30, np.array([0.9, 0.8]))
        self.assertGreater(layers["energy_ratio"], 0)

    def test_layer_time(self):
        s = PrintSettings(2, 0.15, "grid", 5, 3, 0.2, 0.42, 0.45, 245, 40, 45)
        t = thermal.layer_time(s, CFG, np.array([2.0, 40.0, 1200.0]))
        self.assertLess(t[0], 5)  # too short to be slowed to 12 s at the minimum speed
        self.assertEqual(t[1], 12)
        self.assertTrue(70 < t[2] < 130, t[2])  # 1200 mm3 at about 16.6 x 0.8 mm3/s
        self.assertEqual(float(thermal.layer_time(s, CFG, 40.0)), 12)

    def test_fan(self):
        np.testing.assert_allclose(thermal.fan_at(CFG, np.array([9., 9., 9., 9., 12., 21., 30., 90.])),
                                   [0, 0, 0, 60, 60, 40, 20, 20])
        self.assertEqual(float(thermal.fan_at(CFG, 9.0)), 60)


if __name__ == "__main__":
    unittest.main()
