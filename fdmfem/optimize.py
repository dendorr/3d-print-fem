"""Search print settings for the lightest part that reaches a required safety factor.

``evaluate(settings, build_direction, modifiers)`` is expensive, so this is a greedy search: one lever at a
time, in the order an engineer would try them, dropping a lever as soon as it stops paying, then removing
whatever turns out not to be needed. The ranking uses only the evaluated numbers.

A modifier is ``{"center_mm", "size_mm", "wall_loops", "sparse_infill_density"}``: an axis-aligned box in the
part frame of ``critical_point_mm``. ``settings.fan_speed`` is fan_min_speed (long layers). The maximum, used on
short layers, is searched only if the settings object has a ``fan_max_speed`` field.
"""
from dataclasses import asdict, replace
import json
import math

import numpy as np

from .failure import MODES, is_interlayer

MAX_EVALUATIONS = 25
SPREAD = 0.10          # mesh-convergence spread of the safety factor: estimate, pass the measured one
MIN_GAIN = 0.01        # a smaller relative safety change counts as no effect (estimate)
MAX_WALLS = 8          # estimate: more loops than this rarely fit a thin section
DENSE = 0.60           # global infill above this is only a last resort
INFILL_STEPS = (0.10, 0.15, 0.20, 0.25, 0.40, 0.60, 0.80)
MODIFIER_MM = 16.0     # edge of the local reinforcement box (estimate)
T_MARGIN_C = 5.0       # stay this far below the filament maximum (estimate)
NAMES = {
    "wall_loops": "walls", "sparse_infill_density": "infill", "sparse_infill_pattern": "infill pattern",
    "nozzle_temperature": "nozzle temperature", "fan_speed": "minimum part fan",
    "fan_max_speed": "maximum part fan", "layer_height": "layer height",
    "inner_wall_line_width": "inner wall width", "build_direction": "build direction",
}


def limits_from(config):
    """Search limits from a resolved Studio config (Catalog.settings). The dict may be edited before use."""
    def number(key):
        raw = config.get(key)
        if isinstance(raw, (list, tuple)):
            raw = raw[0] if raw else None
        return None if raw in (None, "", "nil") else float(str(raw).rstrip("%"))

    def pair(low, high):
        values = number(low), number(high)
        return None if None in values else values

    nozzle = number("nozzle_diameter")
    return {"nozzle_temperature": pair("nozzle_temperature_range_low", "nozzle_temperature_range_high"),
            "fan": pair("fan_min_speed", "fan_max_speed"),
            "layer_height": pair("min_layer_height", "max_layer_height"),
            "line_width": (round(1.05 * nozzle, 2), round(1.55 * nozzle, 2)),  # estimate
            "max_volumetric_speed": number("filament_max_volumetric_speed")}  # for evaluate, not searched


def _mass(point):
    return point["mass_g"] + point["support_g"]


def _delta(new, old):
    return (f"safety {new['safety_factor'] - old['safety_factor']:+.2f} for {_mass(new) - _mass(old):+.1f} g, "
            f"{(new['print_time_s'] - old['print_time_s']) / 60:+.0f} min")


def _mode_id(mode):
    """evaluate may report a failure.MODES id or its label."""
    return next((key for key, label in MODES.items() if label == mode), mode)


def _interlayer(mode):
    mode = _mode_id(mode)
    return not isinstance(mode, str) and bool(is_interlayer(mode))


def _show(field, value):
    if field == "sparse_infill_density":
        return f"{value:.0%}"
    if field == "build_direction":
        return "[" + ", ".join(f"{v:.2g}" for v in value) + "]"
    return value if isinstance(value, str) else f"{value:g}"


def _differences(a, b):
    a, b = asdict(a), asdict(b)
    return [field for field in a if a[field] != b[field]]


def _pareto(points):
    """Designs that no other design beats on safety, mass and time together."""
    goals = [(-p["safety_factor"], _mass(p), p["print_time_s"]) for p in points]
    front = [p for p, own in zip(points, goals)
             if not any(other != own and all(a <= b for a, b in zip(other, own)) for other in goals)]
    return sorted(front, key=_mass)


# shortcut: greedy, one lever at a time, so a gain that needs two levers together can be missed and the Pareto
# front holds only evaluated designs; try lever pairs if a real part shows it.
class _Search:
    def __init__(self, evaluate, base, limits, target, progress):
        if not (math.isfinite(target) and target > 0):
            raise ValueError("The target safety factor must be positive")
        self.evaluate, self.limits, self.progress = evaluate, limits, progress
        self.target, self.required = target, target * (1 + limits.get("spread", SPREAD))
        self.budget = limits.get("max_evaluations", MAX_EVALUATIONS)
        self.max_walls = limits.get("max_walls", MAX_WALLS)
        self.warnings, self.rejected, self.added, self.cache = [], {}, {}, {}
        self.count, self.cap, self.oriented = 0, self.budget, False
        for field in ("nozzle_temperature", "layer_height"):
            if limits.get(field):
                low, high = limits[field]
                value = getattr(base, field)
                if not low <= value <= high:
                    base = replace(base, **{field: float(min(max(value, low), high))})
                    self.warnings.append(f"The current {NAMES[field]} {value:g} is outside the range {low:g} to "
                                         f"{high:g}; {getattr(base, field):g} was used.")
        self.base = self.s = base
        self.mods, self.best = (), None

    # Evaluation and comparison

    def key(self, settings, mods):
        return json.dumps([asdict(settings), mods], sort_keys=True)

    def label(self, settings, mods):
        parts = [f"{NAMES.get(f, f)} {_show(f, getattr(settings, f))}" for f in _differences(self.s, settings)]
        if len(mods) != len(self.mods):
            parts.append("local box" if len(mods) > len(self.mods) else "no local box")
        return ", ".join(parts) or "current design"

    def measure(self, settings, mods=()):
        """Evaluated point, or None if it failed or the budget is spent."""
        key = self.key(settings, mods)
        if key not in self.cache:
            if self.count >= self.cap:
                return None
            self.count += 1
            if self.progress:
                self.progress(f"Evaluation {self.count} of at most {self.budget}: {self.label(settings, mods)}")
            try:
                point = dict(self.evaluate(settings, settings.build_direction, list(mods)))
                if math.isnan(point["safety_factor"]):
                    raise ValueError("the safety factor is not a number")
            except (ValueError, RuntimeError) as error:  # solver raises RuntimeError
                label = self.label(settings, mods)
                self.rejected[label] = {"change": label, "reason": f"evaluation failed: {error}"}
                point = None
            else:
                point.update(settings=asdict(settings), build_direction=list(settings.build_direction),
                             modifiers=list(mods))
            self.cache[key] = point
        return self.cache[key]

    def tier(self, point):
        """2: target with margin, 1: target only, 0: below target."""
        return 2 if point["safety_factor"] >= self.required else int(point["safety_factor"] >= self.target)

    def cost(self, point):
        """Lightest first, then fastest, then closest to the current settings."""
        changed = sum(point["settings"][f] != v for f, v in asdict(self.base).items())
        return round(_mass(point), 1), round(point["print_time_s"] / 60), changed + len(point["modifiers"])

    def better(self, new, free):
        cur = self.best
        if self.tier(new) != self.tier(cur):
            return self.tier(new) > self.tier(cur)
        safety, old = new["safety_factor"], cur["safety_factor"]
        gain = safety > old * (1 + MIN_GAIN)
        if self.tier(cur) == 2:
            return self.cost(new) < self.cost(cur) or (free and gain)
        return gain or (_mass(new) < _mass(cur) - 0.05 and safety >= old * (1 - MIN_GAIN))

    def accept(self, point, settings, mods):
        self.rejected.pop(self.label(settings, mods), None)
        for field in _differences(self.s, settings):
            self.added[field] = (self.best, point)
        if len(mods) > len(self.mods):
            self.added[f"box {len(self.mods)}"] = (self.best, point)
        self.best, self.s, self.mods = point, settings, mods

    def attempt(self, settings, mods=None, free=False, reducing=False):
        """True if accepted, False if it did not pay, None if it could not be evaluated."""
        mods = self.mods if mods is None else mods
        label = self.label(settings, mods)
        new = self.measure(settings, mods)
        if new is None:
            return None
        cur = self.best
        if (self.tier(new) == 2 and self.cost(new) < self.cost(cur)) if reducing else self.better(new, free):
            self.accept(new, settings, mods)
            return True
        if self.tier(new) < self.tier(cur):
            why = f"safety {new['safety_factor']:.2f} falls below the {'margin' if self.tier(new) else 'target'}"
        elif new["safety_factor"] <= cur["safety_factor"] * (1 + MIN_GAIN):
            why = "no useful safety gain"
        else:
            why = "heavier or slower than needed"
        self.rejected[label] = {"change": label, "reason": f"{why} ({_delta(new, cur)})"}
        return False

    def change(self, free=False, **fields):
        return self.attempt(replace(self.s, **fields), free=free)

    # Levers, in the order they are tried

    def orientation(self):
        """Only for failures between layers: lay the layers along the other two axes."""
        if self.oriented or self.tier(self.best) == 2 or not _interlayer(self.best["mode"]):
            return
        self.oriented = True
        d = np.asarray(self.s.build_direction, float)
        d /= np.linalg.norm(d)
        a = np.cross(d, np.eye(3)[np.abs(d).argmin()])
        a /= np.linalg.norm(a)
        moved = False
        for side in (a, np.cross(d, a)):
            moved |= bool(self.change(build_direction=tuple(round(float(v), 6) + 0.0 for v in side)))
        if moved and self.best["support_g"] > 0:  # same layer planes upside down, different supports
            self.change(build_direction=tuple(0.0 - v for v in self.s.build_direction))

    def walls(self):
        start = self.s.wall_loops
        for count in sorted({min(start + step, self.max_walls) for step in (2, 4, 6)}):
            if self.tier(self.best) == 2 or count <= self.s.wall_loops:
                break
            if self.change(wall_loops=count) is False:
                break

    def local(self):
        side = self.limits.get("modifier_mm", MODIFIER_MM)
        for _ in range(2):  # the weak point may move once the first box is in
            point = self.best.get("critical_point_mm")
            if self.tier(self.best) == 2 or point is None or any(
                    all(abs(p - c) <= h / 2 for p, c, h in zip(point, box["center_mm"], box["size_mm"]))
                    for box in self.mods):
                return
            box = {"center_mm": [round(float(v), 2) for v in point], "size_mm": [side] * 3,
                   "wall_loops": min(self.s.wall_loops + 2, self.max_walls),
                   "sparse_infill_density": max(self.s.sparse_infill_density, 0.40)}
            if not self.attempt(self.s, self.mods + (box,)):
                return

    def infill(self):
        for pattern in ("gyroid", "cubic"):
            s = self.s
            if self.tier(self.best) < 2 and s.sparse_infill_density < 1 and pattern != s.sparse_infill_pattern:
                self.change(sparse_infill_pattern=pattern)
        for density in (0.40, DENSE):
            if self.tier(self.best) < 2 and density > self.s.sparse_infill_density:
                if self.change(sparse_infill_density=density) is False:
                    break

    def extrusion(self):
        """Temperature and fan cost no material."""
        if self.limits.get("nozzle_temperature"):
            low, high = self.limits["nozzle_temperature"]
            top, now = high - T_MARGIN_C, self.s.nozzle_temperature
            up = float(min(now + 10, top))
            if up > now and self.change(free=True, nozzle_temperature=up):
                if top > up:
                    self.change(free=True, nozzle_temperature=float(top))
            elif max(now - 10, low) < now:
                self.change(free=True, nozzle_temperature=float(max(now - 10, low)))
        if self.limits.get("fan"):
            top = getattr(self.s, "fan_max_speed", None)
            if top is not None and top > self.s.fan_speed:  # least cooling on short layers
                self.change(free=True, fan_max_speed=self.s.fan_speed)
            for fan in self.limits["fan"]:
                if fan != self.s.fan_speed:
                    top = getattr(self.s, "fan_max_speed", None)
                    keep = {} if top is None else {"fan_max_speed": max(top, float(fan))}
                    if self.change(free=True, fan_speed=float(fan), **keep):
                        break

    def layers(self):
        if self.limits.get("layer_height"):
            low, high = self.limits["layer_height"]
            now = self.s.layer_height
            for height in (round(now - 0.04, 2), round(now + 0.04, 2)):
                if low - 1e-9 <= height <= high + 1e-9 and self.change(layer_height=height):
                    break
        if self.limits.get("line_width"):
            low, high = self.limits["line_width"]
            for width in (round((low + high) / 2, 2), high):
                if self.tier(self.best) < 2 and width > self.s.inner_wall_line_width:
                    if self.change(inner_wall_line_width=width) is False:
                        break

    def dense(self):
        for density in (0.80, 1.0):
            if self.tier(self.best) < 2 and density > self.s.sparse_infill_density:
                # Studio refuses to slice 100 % infill as grid or gyroid.
                full = {"sparse_infill_pattern": "zig-zag"} if density == 1 else {}
                self.change(sparse_infill_density=density, **full)

    def reductions(self):
        """Lighter or simpler neighbours of the current design."""
        s, base = self.s, self.base
        if self.mods:
            yield s, self.mods[:-1]
        lower = [d for d in INFILL_STEPS if d < s.sparse_infill_density - 1e-9]
        if lower:
            yield replace(s, sparse_infill_density=lower[-1]), self.mods
        if s.wall_loops > min(2, base.wall_loops):
            yield replace(s, wall_loops=s.wall_loops - 1), self.mods
        for field in ("sparse_infill_pattern", "nozzle_temperature", "fan_speed", "fan_max_speed", "layer_height",
                      "inner_wall_line_width", "build_direction"):
            if getattr(s, field, None) != getattr(base, field, None) and not (
                    field == "sparse_infill_pattern" and s.sparse_infill_density == 1):
                yield replace(s, **{field: getattr(base, field)}), self.mods

    def trim(self):
        while self.tier(self.best) == 2:
            for settings, mods in self.reductions():
                if self.attempt(settings, mods, reducing=True):
                    break
            else:
                return

    # Result

    def choose(self):
        """A rejected side branch may still be the best design evaluated."""
        points = [p for p in self.cache.values() if p]
        top = max(self.tier(p) for p in points)
        if top:
            pool = [p for p in points if self.tier(p) == top]
        else:
            strongest = max(p["safety_factor"] for p in points)
            pool = [p for p in points if p["safety_factor"] >= strongest * (1 - MIN_GAIN)]
        pick = min(pool, key=self.cost)
        if self.best not in pool or self.cost(pick) < self.cost(self.best):
            self.accept(pick, type(self.base)(**pick["settings"]), tuple(pick["modifiers"]))

    def reasons(self):
        """One line per change, with its effect measured by taking that change back out."""
        base, s, mods = self.base, self.s, self.mods
        items = [(f, f"{NAMES.get(f, f)} {_show(f, getattr(base, f))} -> {_show(f, getattr(s, f))}",
                  replace(s, **{f: getattr(base, f)}), mods) for f in _differences(base, s)]
        for i, box in enumerate(mods):
            text = (f"local box {box['size_mm'][0]:g} mm at {box['center_mm']}: {box['wall_loops']} walls, "
                    f"{box['sparse_infill_density']:.0%} infill")
            items.append((f"box {i}", text, s, mods[:i] + mods[i + 1:]))
        lines = []
        for name, text, settings, without in items:
            # Reverting only the pattern of a 100 % design gives something Studio cannot slice.
            unsliceable = name == "sparse_infill_pattern" and s.sparse_infill_density == 1
            old = None if unsliceable else self.measure(settings, without)
            if old is not None:
                lines.append(f"{text}: {_delta(self.best, old)}")
            elif name in self.added:
                before, after = self.added[name]
                lines.append(f"{text}: {_delta(after, before)} (measured when it was added)")
            else:
                lines.append(f"{text}: effect not measured on its own")
        return lines

    def dense_warning(self, points):
        def density(p):
            return p["settings"]["sparse_infill_density"]

        dense = [p for p in points if density(p) > DENSE]
        if self.base.sparse_infill_density > DENSE or not dense:
            return
        chosen = density(self.best) > DENSE
        d = self.best if chosen else max(dense, key=lambda p: p["safety_factor"])
        other = max((p for p in points if density(p) <= DENSE), key=lambda p: (p["safety_factor"], -_mass(p)))
        self.warnings.append(
            f"Infill above {DENSE:.0%} was tried because nothing else reached the target. {density(d):.0%} infill "
            f"against the strongest design at {density(other):.0%}: {_delta(d, other)}; safety "
            f"{d['safety_factor']:.2f} vs {other['safety_factor']:.2f}, weakest bond {d['bond_min']:.2f} vs "
            f"{other['bond_min']:.2f}, residual stress {d['residual_mpa']:.1f} vs {other['residual_mpa']:.1f} MPa. "
            + ("It is recommended on these numbers; check the first parts for delamination and warping." if chosen
               else "It is not recommended."))

    def advice(self):
        x, y, z = self.best["critical_point_mm"]
        mode = _mode_id(self.best["mode"])
        turn = "turn or split the part so the layers run along the load there, " if _interlayer(mode) else ""
        return (f"No setting tried reaches the target. The part fails by {MODES.get(mode, mode)} near "
                f"({x:.1f}, {y:.1f}, {z:.1f}) mm, so change the geometry there: {turn}widen the fillet, thicken that "
                "section, spread the load with a washer or a larger contact, or split the part differently.")

    def run(self):
        self.best = baseline = self.measure(self.base)
        if baseline is None:
            raise ValueError("The current settings could not be evaluated: "
                             + "; ".join(r["reason"] for r in self.rejected.values()))
        if self.tier(self.best) < 2:
            reserved = min(2, self.budget // 8)  # keep calls for the dense last resort
            self.cap = self.budget - reserved
            for lever in (self.walls, self.local, self.infill, self.extrusion, self.layers):
                self.orientation()  # the failure mode can turn interlayer after any change
                if self.tier(self.best) < 2 or lever == self.extrusion:
                    lever()
            self.orientation()
            self.cap = self.budget
            if self.tier(self.best) < 2:
                self.dense()
        self.trim()
        self.choose()
        reasons = self.reasons()
        points = [p for p in self.cache.values() if p]
        self.dense_warning(points)
        tier = self.tier(self.best)
        if tier == 1:
            self.warnings.append(f"Safety {self.best['safety_factor']:.2f} reaches the target {self.target:g} but not "
                                 f"{self.required:.2f}, the target plus the mesh spread.")
        if self.count >= self.budget:
            self.warnings.append(f"The search used all {self.budget} evaluations.")
        return {"reached": tier > 0, "with_margin": tier == 2, "target": self.target, "required": self.required,
                "baseline": baseline, "recommended": self.best, "pareto": _pareto(points), "reasons": reasons,
                "warnings": self.warnings, "rejected": list(self.rejected.values()), "evaluations": self.count,
                "advice": None if tier else self.advice()}


def optimize(evaluate, base, limits, target, progress=None):
    """Recommend settings reaching ``target`` safety factor with the least mass, then the least time.

    ``base`` is a PrintSettings; ``limits`` comes from ``limits_from`` and may also set ``spread``,
    ``max_evaluations``, ``max_walls`` and ``modifier_mm``. ``progress`` receives one string per evaluation.
    """
    return _Search(evaluate, base, limits, target, progress).run()
