"""Optimizer against analytic evaluate functions whose optimum is known."""
from dataclasses import asdict, dataclass, replace
import unittest
import zlib

from fdmfem.optimize import limits_from, optimize
from fdmfem.slicer import PrintSettings

BASE = PrintSettings(wall_loops=2, sparse_infill_density=0.15, sparse_infill_pattern="grid", top_shell_layers=5,
                     bottom_shell_layers=3, layer_height=0.2, outer_wall_line_width=0.42,
                     inner_wall_line_width=0.45, nozzle_temperature=245.0, fan_speed=40.0, infill_direction=45.0)
LIMITS = {"nozzle_temperature": (230.0, 270.0), "fan": (20.0, 60.0), "layer_height": (0.08, 0.28),
          "line_width": (0.42, 0.62)}


def fake(safety, mode="road break", support=lambda s: 0.0):
    calls = []

    def evaluate(s, direction, modifiers):
        calls.append((s, modifiers))
        assert tuple(direction) == tuple(s.build_direction)
        mass = 10 + 3 * s.wall_loops + 20 * s.sparse_infill_density + len(modifiers)
        return dict(safety_factor=safety(s, modifiers), mass_g=mass, support_g=support(s), print_time_s=100 * mass,
                    bond_min=1.0, residual_mpa=0.0, critical_point_mm=[1.0, 2.0, 3.0], mode=mode)

    evaluate.calls = calls
    return evaluate


def walls_only(s, modifiers):
    return 1 + 0.3 * (s.wall_loops - 2)


class OptimizeTest(unittest.TestCase):
    def run_fake(self, evaluate, target=1.5, base=BASE, **limits):
        out = optimize(evaluate, base, LIMITS | limits, target)
        self.assertEqual(out["evaluations"], len(evaluate.calls))
        self.assertLessEqual(len(evaluate.calls), limits.get("max_evaluations", 25))
        self.assertEqual(len(evaluate.calls), len({repr(c) for c in evaluate.calls}), "a design was repeated")
        return out, out["recommended"]["settings"]

    def test_known_optimum(self):
        evaluate = fake(walls_only)
        out, s = self.run_fake(evaluate)
        # 1.5 plus 10 % spread needs 1.65: five walls, and infill that does nothing goes to the floor.
        self.assertEqual((s["wall_loops"], s["sparse_infill_density"]), (5, 0.10))
        self.assertTrue(out["with_margin"])
        self.assertIsNone(out["advice"])
        self.assertIn("walls 2 -> 5: safety +0.90 for +9.0 g, +15 min", out["reasons"])
        self.assertFalse([c for c, _ in evaluate.calls if c.sparse_infill_density > 0.6])
        front = [p["safety_factor"] for p in out["pareto"]]
        self.assertTrue(front and len(front) <= out["evaluations"])

    def test_passing_base_is_lightened(self):
        out, s = self.run_fake(fake(lambda s, m: 3.0), base=replace(BASE, wall_loops=5))
        self.assertEqual((s["wall_loops"], s["sparse_infill_density"]), (2, 0.10))
        self.assertTrue(out["rejected"] == [] or out["with_margin"])

    def test_dense_infill_helps(self):
        out, s = self.run_fake(fake(lambda s, m: 1 + (s.sparse_infill_density - 0.15)), target=1.4)
        self.assertEqual(s["sparse_infill_density"], 0.80)
        warning = " ".join(out["warnings"])
        self.assertIn("Infill above 60%", warning)
        self.assertIn("80% infill against the strongest design at 60%: safety +0.20 for +4.0 g", warning)
        self.assertIn("recommended on these numbers", warning)

    def test_dense_infill_hurts(self):
        def safety(s, m):
            rho = s.sparse_infill_density
            return 1 + 0.5 * min(rho, 0.6) - 2 * max(rho - 0.6, 0)

        out, s = self.run_fake(fake(safety), target=3)
        self.assertEqual(s["sparse_infill_density"], 0.6)
        self.assertFalse(out["reached"])
        self.assertIn("It is not recommended.", " ".join(out["warnings"]))
        self.assertIn("infill 80%", " ".join(r["change"] for r in out["rejected"]))

    def test_dense_infill_useless(self):
        out, s = self.run_fake(fake(lambda s, m: 1 + 0.02 * (s.wall_loops - 2)), target=3)
        self.assertEqual(s["sparse_infill_density"], 0.15)
        self.assertEqual(s["wall_loops"], 8)
        self.assertIn("It is not recommended.", " ".join(out["warnings"]))

    def test_unreachable_target(self):
        out, s = self.run_fake(fake(lambda s, m: 0.5, mode="delamination"), target=2)
        self.assertEqual((s["wall_loops"], s["sparse_infill_density"]), (2, 0.15))
        self.assertEqual(out["reasons"], [])
        self.assertIn("delamination near (1.0, 2.0, 3.0) mm", out["advice"])
        self.assertIn("layers run along the load", out["advice"])

    def test_orientation_for_interlayer_failure(self):
        out, s = self.run_fake(fake(lambda s, m: 2.0 if abs(s.build_direction[2]) < 0.5 else 0.8, mode=2))
        self.assertEqual(s["build_direction"][2], 0.0)
        self.assertEqual(s["wall_loops"], 2)
        self.assertIn("build direction [0, 0, 1] -> [", " ".join(out["reasons"]))

    def test_no_orientation_for_in_layer_failure(self):
        evaluate = fake(walls_only)
        self.run_fake(evaluate)
        self.assertEqual({c.build_direction for c, _ in evaluate.calls}, {(0.0, 0.0, 1.0)})

    def test_local_box(self):
        out, s = self.run_fake(fake(lambda s, m: 2.0 if m else 1.0))
        self.assertEqual(s["wall_loops"], 2)
        self.assertEqual(out["recommended"]["modifiers"][0]["center_mm"], [1.0, 2.0, 3.0])
        self.assertIn("local box 16 mm", " ".join(out["reasons"]))

    def test_noisy_evaluate(self):
        def safety(s, m):
            noise = zlib.crc32(repr((s, m)).encode()) / 2**31 - 1
            return walls_only(s, m) * (1 + 0.02 * noise)

        out, s = self.run_fake(fake(safety))
        self.assertTrue(out["with_margin"])
        self.assertIn(s["wall_loops"], (5, 6))

    def test_failing_candidate_is_skipped_and_reported(self):
        def safety(s, m):
            if s.wall_loops == 4:
                raise ValueError("mesh too fine")
            return walls_only(s, m)

        out, s = self.run_fake(fake(safety))
        self.assertEqual(s["wall_loops"], 5)
        self.assertIn("evaluation failed: mesh too fine", [r["reason"] for r in out["rejected"]])

    def test_failing_base_raises(self):
        def safety(s, m):
            raise ValueError("no load")

        with self.assertRaisesRegex(ValueError, "no load"):
            optimize(fake(safety), BASE, LIMITS, 1.5)

    def test_budget(self):
        for budget in (1, 6, 12):
            out, _ = self.run_fake(fake(walls_only, mode="delamination"), target=9, max_evaluations=budget)
            self.assertIn(f"The search used all {budget} evaluations.", out["warnings"])

    def test_temperature_and_fan_stay_in_limits(self):
        evaluate = fake(lambda s, m: 1 + 0.02 * (s.nozzle_temperature - 245) + 0.01 * (40 - s.fan_speed))
        out, s = self.run_fake(evaluate, base=replace(BASE, nozzle_temperature=290.0), target=5)
        self.assertLessEqual(max(c.nozzle_temperature for c, _ in evaluate.calls), 270)
        self.assertTrue(all(20 <= c.fan_speed <= 60 for c, _ in evaluate.calls))
        self.assertEqual((s["nozzle_temperature"], s["fan_speed"]), (270.0, 20.0))
        self.assertIn("outside the range", out["warnings"][0])

    def test_maximum_fan_is_searched_when_the_settings_have_it(self):
        base = replace(BASE, fan_speed=20.0, fan_max_speed=60.0)
        out, s = self.run_fake(fake(lambda s, m: 1 + 0.02 * (60 - s.fan_max_speed)), base=base)
        self.assertEqual((s["fan_speed"], s["fan_max_speed"]), (20.0, 20.0))
        self.assertIn("maximum part fan 60 -> 20: safety +0.80 for +0.0 g, +0 min", out["reasons"])

    def test_progress(self):
        seen = []
        out = optimize(fake(walls_only), BASE, LIMITS, 1.5, seen.append)
        self.assertEqual(len(seen), out["evaluations"])

    def test_limits_from_config(self):
        limits = limits_from({
            "nozzle_diameter": ["0.4"], "nozzle_temperature_range_low": ["230"],
            "nozzle_temperature_range_high": ["270"], "fan_min_speed": ["20"], "fan_max_speed": ["60"],
            "min_layer_height": ["0.08"], "max_layer_height": ["0.28"],
            "filament_max_volumetric_speed": ["18", "21"]})
        self.assertEqual(limits, LIMITS | {"max_volumetric_speed": 18.0})


if __name__ == "__main__":
    unittest.main()
