"""Printed test coupons that calibrate a filament on your own printer.

All coupons are plain bars in three-point bending: two supports L apart, a strap of width w in the
middle. Nothing is clamped, the largest moment is at mid-span, and the break load is

    F = 2 * flexural_strength * b * h^2 / (3 * (L - w/2))    b width, h thickness along the load

    flat, upright  80 x 10 x 4 mm, L = 64 (the ISO 178 bar), w = 4: F = 1.72 N per MPa = 0.175 kg per MPa
                   datasheet PETG bending strength 48..75 MPa -> 8..13 kg
    infill         170 x 25 x 15 mm, L = 150, w = 20: F = 26.8 N per MPa = 2.73 kg per MPa
                   PETG Basic gyroid 10..25 % or grid up to 15 % -> about 3..16 kg

    python -m fdmfem.coupons export DIR
    python -m fdmfem.coupons fit results.json
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
from scipy import stats

from . import thermal
from .failure import CRITICAL_MM
from .materials import _DATABASE, _DENSE, Material, infill_C_and_strength, material_for
from .profiles import Catalog
from .slicer import PrintSettings

G0 = 9.80665
# Size (x, y, z) as printed, support span, width, thickness along the load, strap width; all mm.
GEOMETRY = {"flat": ((80., 10., 4.), 64., 10., 4., 4.),
            "upright": ((4., 10., 80.), 64., 10., 4., 4.),
            "infill": ((170., 25., 15.), 150., 25., 15., 20.)}
# Data-sheet MPa: tensile XY, tensile Z (ISO 527), bending XY, bending Z (ISO 178), name of the sheet.
DATASHEET = {fid: (r["sigma_xy"], r["sigma_z"], r["flex_xy"], r["flex_z"], f"{r['name']} TDS")
             for fid, r in _DATABASE["materials"].items() if "flex_xy" in r}
# Presets whose speeds and cooling stand for "your usual settings" when computing the coupon layer time.
_PRINTER, _PROCESS = "Bambu Lab H2S 0.4 nozzle", "0.20mm Standard @BBL H2S"
# Estimate for other filaments: a rectangular section that yields fully carries 1.5x the elastic moment.
DEFAULT_FLEX_RATIO = 1.5

_SOLID_PRINT = [
    "Wall loops: 20 (the walls fill the whole bar, no infill is left).",
    "Quality > 'Only one wall on top surfaces': off ('Not apply').",
    "Layer height, temperature, speed and cooling: the same you use for real parts.",
    "Print all 5 copies together on one plate, printed by layer (not one object at a time).",
]
COUPONS = {
    "flat": dict(
        title="Flat bar (strength and stiffness along the printed lines)", copies=5,
        print=["Lay it flat, as the STL opens: 80 x 10 on the plate, 4 mm tall. About 25 min for 5."] + _SOLID_PRINT,
        load=["Supports 64 mm apart. Rest the bar as it was printed (plate side down), 8 mm sticking out each end.",
              "A zip tie or strap about 4 mm wide round the middle."]),
    "upright": dict(
        title="Upright bar (strength and stiffness between layers)", copies=5,
        print=["Stand it up, as the STL opens: 4 x 10 on the plate, 80 mm tall. Add an 8 mm outer brim. About 1 h 40."]
        + _SOLID_PRINT,
        load=["Supports 64 mm apart. Lay the bar on a 10 mm wide face, 8 mm sticking out each end.",
              "A zip tie or strap about 4 mm wide round the middle."]),
    "infill": dict(
        title="Infill block (strength and stiffness of the sparse infill)", copies=3,
        print=["Lay it flat, as the STL opens: 170 x 25 on the plate, 15 mm tall. About 1 h 10 for 3.",
               "Wall loops: 0.  Top shell layers: 0.  Bottom shell layers: 0.",
               "Infill density and pattern: the ones you use for real parts (put them in results.json)."],
        load=["Supports 150 mm apart. Rest the block as printed, 10 mm sticking out each end.",
              "A strap 2 cm wide round the middle, so it does not crush the lattice."]),
}
WRITE_DOWN = ["break_kg (or break_n): the highest load the bar held.",
              "deflection_kg and deflection_mm: how far the middle moved down under a smaller known weight.",
              "break_offset_mm: distance from the middle of the bar to the crack (0 if in the middle).",
              "width_mm and thickness_mm at the middle, if you have calipers (leave null otherwise).",
              "strap_mm: only if your strap is not the width asked above."]


def coupon_stl(kind) -> bytes:
    """Closed binary STL of one coupon, already in its print orientation."""
    if kind not in GEOMETRY:
        raise ValueError(f"Unknown coupon {kind!r}. Choose one of: {', '.join(GEOMETRY)}.")
    x, y, z = GEOMETRY[kind][0]
    corners = np.array([[i, j, k] for i in (0, x) for j in (0, y) for k in (0, z)], "<f4")
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = corners[[t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]]
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    rec["n"] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    rec["v"] = tris
    return bytes(80) + struct.pack("<I", len(tris)) + rec.tobytes()


def flexural_ratios(filament_id):
    """(XY ratio, Z ratio, source) of bending strength over tensile strength."""
    if filament_id in DATASHEET:
        xt, zt, fx, fz, sheet = DATASHEET[filament_id]
        return fx / xt, fz / zt, f"{sheet}, ISO 178 over ISO 527"
    return DEFAULT_FLEX_RATIO, DEFAULT_FLEX_RATIO, "estimate, plastic-section theory"


def break_kg(kind, strength_mpa):
    _, span, b, h, strap = GEOMETRY[kind]
    return 2 * strength_mpa * b * h * h / (3 * (span - strap / 2)) / G0


def summarize(values):
    """Mean, sample scatter, Student-t 95 % interval of the mean and one-sided 95 % lower bound
    for the next single specimen (the design value)."""
    v = np.asarray(values, float)
    n, mean = len(v), float(v.mean())
    if n < 2:
        return dict(n=n, mean=mean, std=None, cov=None, ci95=None, design=None)
    std = float(v.std(ddof=1))
    half = float(stats.t.ppf(.975, n - 1)) * std / math.sqrt(n)
    low = mean - float(stats.t.ppf(.95, n - 1)) * std * math.sqrt(1 + 1 / n)
    return dict(n=n, mean=mean, std=std, cov=std / mean, ci95=[mean - half, mean + half],
                design=low if low > 0 else None)


def _number(row, key, label, low, high, default=None):
    value = row.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{label}: {key} must be a number from {low:g} to {high:g}, got {value!r}.")
    return float(value)


def _newtons(row, stem, label, max_n):
    if row.get(stem + "_n") is not None and row.get(stem + "_kg") is not None:
        raise ValueError(f"{label}: give {stem}_n or {stem}_kg, not both.")
    if row.get(stem + "_kg") is not None:
        return _number(row, stem + "_kg", label, .05, max_n / G0) * G0
    return _number(row, stem + "_n", label, .5, max_n)


def _check(value, prior, low, high, label, what, warnings):
    """Reject unit mistakes (about 10x), warn about surprising values."""
    ratio = value / prior
    if not low <= ratio <= high:
        raise ValueError(f"{label}: {what} {value:.3g} MPa is impossible next to the expected {prior:.3g} MPa. "
                         "Check kg against N, mm, and the coupon kind.")
    if not .6 <= ratio <= 1.7:
        warnings.append(f"{label}: {what} {value:.3g} MPa is far from the expected {prior:.3g} MPa. "
                        "Check the units. If they are right this is your real result (wet filament, cold "
                        "layers or under-extrusion can do it).")


def _specimen(row, label, warnings):
    """Flexural stress (MPa, or None) and the deflection data (or None) of one coupon."""
    kind = row["kind"]
    size, span0, b0, h0, strap0 = GEOMETRY[kind]
    b = _number(row, "width_mm", label, .8 * b0, 1.2 * b0, b0)
    h = _number(row, "thickness_mm", label, .8 * h0, 1.2 * h0, h0)
    span = _number(row, "span_mm", label, .75 * span0, max(size) - 4, span0)
    strap = _number(row, "strap_mm", label, 1, 30, strap0)
    offset = abs(_number(row, "break_offset_mm", label, -max(size) / 2, max(size) / 2, 0.))
    force = _newtons(row, "break", label, 2000)
    load = _newtons(row, "deflection", label, 2000)
    sag = _number(row, "deflection_mm", label, .1, span / 4)
    if (load is None) != (sag is None):
        raise ValueError(f"{label}: deflection needs both deflection_mm and deflection_kg (or deflection_n).")
    if load is not None and force is not None and load >= force:
        raise ValueError(f"{label}: the deflection weight must be smaller than the break load.")
    stress = None
    if force is not None:
        if offset > .35 * span:
            warnings.append(f"{label}: broke at or near a support, not counted. Print another one.")
        else:
            if offset > max(.1 * span, strap / 2):
                warnings.append(f"{label}: broke {offset:g} mm from the middle (weak spot or bad support); "
                                "stress taken at the crack.")
            # Bending moment at the crack, the load being spread over the strap width.
            moment = force / 2 * (span / 2 - offset) - force / (2 * strap) * max(strap / 2 - offset, 0)**2
            stress = 6 * moment / (b * h * h)
    bending = None
    if load is not None:
        if sag < 2:
            warnings.append(f"{label}: deflection {sag:g} mm is small, a 0.5 mm reading error matters a lot.")
        if force is not None and load > .7 * force:
            warnings.append(f"{label}: deflection weight is above 70 % of the break load, the bar was yielding.")
        bending = (load / sag, span, b, h)
    return stress, bending


def _modulus(bending, e_over_g):
    stiffness, span, b, h = bending
    # Timoshenko three-point bending: bending plus shear compliance.
    return stiffness * (span**3 / (48 * b * h**3 / 12) + e_over_g * span / (4 * 5 / 6 * b * h))


def _property(name, values, prior, warnings, scatter_limit):
    if not values:
        return dict(n=0, mean=prior, std=None, cov=None, ci95=None, design=prior, prior=prior,
                    source="not measured, estimate kept")
    s = summarize(values)
    if s["n"] < 3:
        warnings.append(f"{name}: only {s['n']} specimen(s), this is not a reliable value. Test at least 5.")
    elif s["n"] < 5:
        warnings.append(f"{name}: {s['n']} specimens, the 95 % interval is wide. 5 are better.")
    if s["cov"] is not None and s["cov"] > scatter_limit:
        warnings.append(f"{name}: scatter {100 * s['cov']:.0f} % is high (above {100 * scatter_limit:.0f} %). "
                        "Check the filament is dry and how the load was read, then repeat.")
    return dict(s, prior=prior, source="measured")


def _preset(filament_id):
    """Installed Bambu settings of this filament, or the bare id when Studio or the preset is missing."""
    try:
        catalog = Catalog()
        for name in catalog.filaments(_PRINTER):
            config = catalog.settings(_PRINTER, name, _PROCESS)
            if config.get("filament_id") == filament_id:
                return config
    except (OSError, ValueError):
        pass
    return {"filament_id": filament_id}


def coupon_print(filament_id, settings, config=None):
    """Thermal state of the upright bars, printed together as the instructions say.

    settings: nozzle_temperature, layer_height and optionally layer_time_s and fan_pct read from the slicer.
    Returns bond (weld relative to the data-sheet coupon), residual_per_mpa (shrinkage tension per MPa of
    modulus), layer_time_s and fan_pct. ValueError when the thermal model does not know the material.
    """
    config = config or _preset(filament_id)
    th = thermal.thermal_for(config)
    h, width = settings.layer_height, th.coupon.line_width_mm
    try:
        widths = PrintSettings.from_bambu(config)
        inner, outer = widths.inner_wall_line_width, widths.outer_wall_line_width
    except ValueError:
        inner = outer = width
    time = getattr(settings, "layer_time_s", None)
    if time is None:
        (x, y, _), copies = GEOMETRY["upright"][0], COUPONS["upright"]["copies"]
        sliced = SimpleNamespace(layer_height=h, inner_wall_line_width=inner, outer_wall_line_width=outer)
        time = float(thermal.layer_time(sliced, config, copies * x * y * h))
    fan = getattr(settings, "fan_pct", None)
    if fan is None:
        fan = float(thermal.fan_at(config, time)) if "fan_min_speed" in config else th.coupon.fan_pct
    cond = thermal.BondConditions(
        nozzle_c=settings.nozzle_temperature, bed_c=float(thermal._first(config, "textured_plate_temp", 0))
        or th.coupon.bed_c, chamber_c=float(thermal._first(config, "chamber_temperatures", 0)), fan_pct=fan,
        layer_height_mm=h, line_width_mm=inner, layer_time_s=time, z_mm=GEOMETRY["upright"][0][2] / 2)
    return dict(bond=float(thermal.bond_factor(th, cond)), layer_time_s=time, fan_pct=fan,
                residual_per_mpa=float(thermal.residual_stress(th, cond, 1.0, 1.0)))


def analysis_ratio(kind, flex_ratio):
    """Break load the analysis predicts for a coupon over the load really measured on it.

    The analysis knows tensile strength and averages the stress over CRITICAL_MM: in a bar bent through
    its thickness h the average sits a mean depth d below the skin, where the stress is 1 - 2 d / h of the
    peak. A bar really breaks at flex_ratio times the tensile strength.
    """
    depth = CRITICAL_MM / 2 * math.sqrt(2 / math.pi)  # mean of a one-sided Gaussian of sigma CRITICAL_MM / 2
    return 1 / (1 - 2 * depth / GEOMETRY[kind][3]) / flex_ratio


def _part_correction(rows, warnings):
    ratios = []
    for label, row in rows:
        safety = _number(row, "predicted_safety_factor", label, .001, 10000)
        analysis = _newtons(row, "analysis_load", label, 1e6)
        broke = _newtons(row, "break", label, 1e6)
        if safety is None or analysis is None or broke is None:
            raise ValueError(f"{label}: a part needs predicted_safety_factor, analysis_load_kg (or _n) "
                             "and break_kg (or _n).")
        ratio = broke / (safety * analysis)
        if not .05 <= ratio <= 20:
            raise ValueError(f"{label}: broke at {ratio:.3g} times the prediction, impossible. Check the units.")
        ratios.append(ratio)
    if not ratios:
        return None
    # Ratios multiply, so the statistics are on their logarithm.
    logs = np.log(ratios)
    n, mean = len(logs), float(logs.mean())
    out = dict(n=n, factor=math.exp(mean), ci95=None, design=None)
    if n > 1:
        std = float(logs.std(ddof=1))
        half = float(stats.t.ppf(.975, n - 1)) * std / math.sqrt(n)
        out["ci95"] = [math.exp(mean - half), math.exp(mean + half)]
        out["design"] = math.exp(mean - float(stats.t.ppf(.95, n - 1)) * std * math.sqrt(1 + 1 / n))
    else:
        warnings.append("Part correction: one broken part gives no interval. Break at least 3.")
    warnings.append("Part correction applies to parts like the broken ones (same material, loading and "
                    "analysis settings). It is not material data. Compute predicted_safety_factor with the "
                    "material you will keep using, or the same error is corrected twice.")
    return out


def fit(measurements, material, settings=None, *, filament_id=None, bond=None, flex_ratio=None):
    """Turn raw test results into material records for `material_file`.

    measurements: list of dicts, see WRITE_DOWN; "kind" is flat, upright, infill or part.
    material: the starting `Material`. settings: PrintSettings or anything with nozzle_temperature and
    layer_height (see coupon_print), plus sparse_infill_pattern and sparse_infill_density for infill rows.
    bond: weld of the upright coupon print relative to the data-sheet coupon; None computes it from the
    thermal model. flex_ratio: (XY, Z) bending/tensile override.

    Returns material and design_material ({filament_id: record}), properties, infill, part_correction,
    bond_factor, analysis_ratio (see analysis_ratio) and warnings.
    """
    if filament_id is None:
        filament_id = next((k for k, v in _DATABASE["materials"].items() if v["name"] == material.name), None)
        if filament_id is None:
            raise ValueError("Give the filament ID of this material (filament_id).")
    if bond is not None and (isinstance(bond, bool) or not isinstance(bond, (int, float)) or not .05 <= bond <= 3):
        raise ValueError("bond factor must be a number from 0.05 to 3.")
    ratio_xy, ratio_z, ratio_source = flexural_ratios(filament_id)
    if flex_ratio is not None:
        ratio_xy, ratio_z = flex_ratio
        ratio_source = "given by the user"
        if not all(.8 <= r <= 2.5 for r in flex_ratio):
            raise ValueError("flexural ratio must be from 0.8 to 2.5.")
    if not isinstance(measurements, (list, tuple)):
        raise ValueError("measurements must be a list of specimens.")

    rows = {kind: [] for kind in (*GEOMETRY, "part")}
    for i, row in enumerate(measurements, 1):
        if not isinstance(row, dict) or row.get("kind") not in list(rows):
            raise ValueError(f"specimen {i}: kind must be one of {', '.join(rows)}.")
        # Untouched template rows carry no numbers.
        if any(row.get(k) is not None for k in ("break_kg", "break_n", "deflection_mm")):
            rows[row["kind"]].append((f"specimen {i} ({row['kind']})", row))
    if not any(rows.values()):
        raise ValueError("No measurements filled in.")

    warnings, samples = [], {k: [] for k in ("sigma_xy", "sigma_z", "E_xy", "E_z")}
    shear = 2 * (1 + material.nu13)
    for label, row in rows["flat"]:
        stress, bending = _specimen(row, label, warnings)
        if stress is not None:
            along = stress / ratio_xy
            _check(along, material.k_X1 * material.sigma_xy, .15, 2.5, label, "strength along the lines", warnings)
            samples["sigma_xy"].append(along / material.k_X1)
        if bending:
            prior = material.k_E1 * material.E_xy
            e = _modulus(bending, prior / material.E_z * shear)
            _check(e, prior, .2, 4, label, "stiffness", warnings)
            samples["E_xy"].append(e / material.k_E1)
    residual = 0.0
    if rows["upright"] and bond is None:
        bond = 1.0
        if getattr(settings, "nozzle_temperature", None) and getattr(settings, "layer_height", None):
            try:
                cooled = coupon_print(filament_id, settings)
            except ValueError as exc:
                warnings.append(f"{exc} The upright bars are taken as welded like the data sheet.")
            else:
                stiffness = np.mean(samples["E_xy"]) if samples["E_xy"] else material.E_xy
                bond, residual = cooled["bond"], cooled["residual_per_mpa"] * float(stiffness)
                warnings.append(
                    f"Upright bars: at {cooled['layer_time_s']:.0f} s per layer and {cooled['fan_pct']:.0f} % fan the "
                    f"thermal model gives a weld of {bond:.2f} of the data-sheet one and {residual:.1f} MPa of "
                    "shrinkage tension. Both are taken out of the strength between layers, so that the analysis "
                    "does not count the cooling of a part twice.")
        else:
            warnings.append("Give nozzle_c and layer_height_mm, or the upright bars are taken as welded like the "
                            "data sheet whatever their real cooling was.")
    bond = 1.0 if bond is None else bond
    for label, row in rows["upright"]:
        stress, bending = _specimen(row, label, warnings)
        if stress is not None:
            between = (stress / ratio_z + residual) / bond
            _check(between, material.sigma_z, .15, 2.5, label, "strength between layers", warnings)
            samples["sigma_z"].append(between)
        if bending:
            e = _modulus(bending, shear)
            _check(e, material.E_z, .2, 4, label, "stiffness", warnings)
            samples["E_z"].append(e)

    properties = {key: _property(key, samples[key], getattr(material, key), warnings,
                                 .1 if key.startswith("sigma") else .2) for key in samples}
    if any(r.get(k) is None for _, r in rows["flat"] + rows["upright"] for k in ("width_mm", "thickness_mm")):
        warnings.append("Some bars were not measured with calipers, 4 x 10 mm assumed. 0.2 mm on the "
                        "thickness changes strength by 10 % and stiffness by 15 %.")
    if samples["sigma_xy"] or samples["sigma_z"]:
        warnings.append(f"Bars break higher in bending than in pure pull. Results were divided by {ratio_xy:.2f} "
                        f"(lines) and {ratio_z:.2f} (layers) to get tensile strength ({ratio_source}). A part "
                        "loaded mainly in bending will likely hold more than the analysis says.")

    def record(pick, label):
        values = {k: p[pick] for k, p in properties.items()}
        ratios = {k: getattr(material, k) for k in _DATABASE["bead"]}
        counts = ", ".join(f"{len(rows[k])} {k}" for k in GEOMETRY if rows[k])
        temperature = getattr(settings, "nozzle_temperature", None)
        layer = getattr(settings, "layer_height", None)
        where = f"; nozzle {temperature:g} C, layer {layer:g} mm" if temperature and layer else ""
        return dict(name=f"{material.name} ({label})",
                    source=f"Home coupon test: {counts} specimens; bending/tensile {ratio_xy:.2f}/{ratio_z:.2f} "
                           f"({ratio_source}); bond factor {bond:g}{where}",
                    **values, **ratios)

    main = record("mean", "calibrated")
    design = None
    if all(p["design"] is not None for p in properties.values()):
        design = record("design", "calibrated, design value")
    elif any(rows[k] for k in GEOMETRY):
        warnings.append("No design values: each measured property needs at least 2 consistent specimens.")

    capped = .95 * material.k_X1 * main["sigma_xy"]
    if samples["sigma_z"] and main["sigma_z"] > capped:
        warnings.append(f"Layers came out stronger than {capped:.3g} MPa (95 % of the strength along the lines); "
                        "the analysis caps it there. Check the flat bars.")

    infill = None
    if rows["infill"]:
        density = getattr(settings, "sparse_infill_density", None)
        pattern = getattr(settings, "sparse_infill_pattern", None)
        if density is None or not 0 < density <= _DENSE or pattern not in _DATABASE["infill"]:
            raise ValueError("Infill blocks need infill_pattern (a known one) and infill_density_pct of "
                             f"{100 * _DENSE:.0f} or less (denser ones behave like solid plastic).")
        fitted = Material(material.name, material.density,
                          **{k: main[k] for k in (*samples, *_DATABASE["bead"])})
        stiffness, strengths = infill_C_and_strength(fitted, density, pattern)
        compliance = np.linalg.inv(stiffness)
        e_model, s_model = 1 / compliance[0, 0], strengths[0]
        factors = dict(strength=[], stiffness=[])
        for label, row in rows["infill"]:
            stress, bending = _specimen(row, label, warnings)
            if stress is not None:
                value = stress / ratio_xy
                _check(value, s_model, .12, 8, label, "infill strength", warnings)
                factors["strength"].append(value / s_model)
            if bending:
                # Same shear modulus as the infill model: min(E in plane, E up) / 2.7.
                e = _modulus(bending, 2.7 * max(1., compliance[2, 2] / compliance[0, 0]))
                _check(e, e_model, .12, 8, label, "infill stiffness", warnings)
                factors["stiffness"].append(e / e_model)
        stats_by = {k: _property(f"infill {k} factor", v, 1., warnings, .2) for k, v in factors.items()}
        table = _DATABASE["infill"][pattern]

        def scaled(pick):
            row = list(table)
            row[0] *= stats_by["stiffness"][pick]
            row[4] *= stats_by["strength"][pick]
            return {pattern: row}

        infill = dict(pattern=pattern, density=density, predicted_strength_mpa=float(s_model),
                      predicted_modulus_mpa=float(e_model), **stats_by)
        main["infill"] = scaled("mean")
        if design is not None and all(p["design"] is not None for p in stats_by.values()):
            design["infill"] = scaled("design")
        warnings.append("Infill: the block is only a few lattice cells thick, treat its factors as rough. "
                        "Only the in-plane values are measured, the Z ones stay estimates. The factors are "
                        "saved under 'infill' in material.json.")

    expected = {kind: analysis_ratio(kind, ratio) for kind, ratio, key in
                (("flat", ratio_xy, "sigma_xy"), ("upright", ratio_z, "sigma_z")) if samples[key]}
    if expected:
        shown = " and ".join(f"{100 * v:.0f} % ({k})" for k, v in expected.items())
        warnings.append(f"Do not expect the analysis of a coupon to return your break load: it will predict about "
                        f"{shown} of it. It uses tensile strength (bars break {ratio_xy:.2f}/{ratio_z:.2f} times "
                        f"higher in bending) and averages the stress over {CRITICAL_MM:g} mm below the skin, which "
                        "in a 4 mm bar gives back "
                        f"{100 * (analysis_ratio('flat', 1) - 1):.0f} %. This is not corrected away.")

    # Excluded specimens must not produce a "calibrated" record made of the old estimates.
    measured = any(samples.values()) or bool(infill and (infill["strength"]["n"] or infill["stiffness"]["n"]))
    return dict(filament_id=filament_id,
                material={filament_id: main} if measured else None,
                design_material={filament_id: design} if measured and design else None,
                properties=properties, infill=infill,
                part_correction=_part_correction(rows["part"], warnings),
                bond_factor=bond, analysis_ratio=expected, warnings=warnings)


def report(result):
    """Plain-text summary of a `fit` result."""
    lines = []

    def text(value):
        return f"{value:.0f}" if value >= 100 else f"{value:.3g}"

    def add(name, p):
        span = "-" if p["ci95"] is None else f"{text(p['ci95'][0])} to {text(p['ci95'][1])}"
        scatter = "-" if p["cov"] is None else f"{100 * p['cov']:.0f} %"
        design = "-" if p["design"] is None else text(p["design"])
        lines.append(f"  {name:20}{p['n']:>2}  {text(p['mean']):>8}  {span:>16}  {scatter:>6}  {design:>8}"
                     f"  {text(p['prior']):>8}")

    head = f"  {'property':20}{'n':>2}  {'mean':>8}  {'95 % interval':>16}  {'spread':>6}  {'design':>8}  {'before':>8}"
    if result["material"]:
        lines += ["Material (MPa)", head]
        for name, p in result["properties"].items():
            add(name, p)
        if result["infill"]:
            add("infill strength x", result["infill"]["strength"])
            add("infill stiffness x", result["infill"]["stiffness"])
    part = result["part_correction"]
    if part:
        lines += ["", "Real part check (not material data)",
                  f"  real break load = {part['factor']:.2f} x (safety factor x analysis load), n = {part['n']}"]
        if part["ci95"]:
            lines.append("  95 % interval {:.2f} to {:.2f}, design factor {:.2f}".format(
                *part["ci95"], part["design"]))
    lines += [""] + [f"! {w}" for w in result["warnings"]]
    return "\n".join(lines)


def instructions():
    lines = ["CALIBRATE YOUR FILAMENT IN ONE EVENING", "",
             "About 3 h 15 of printing (H2S, PETG Basic, 0.2 mm) and 1 h of testing. Let parts cool overnight",
             "or at least 2 h, and test them the same day.", "",
             "You need: the printer, dry filament, a luggage scale (or a bucket, water and a kitchen scale),",
             "two round pencils, two equal stacks of books, a zip tie about 4 mm wide, a strap 2 cm wide,",
             "a ruler, safety glasses. Calipers help. A bar can snap suddenly: keep feet and face clear and",
             "keep the bucket a few cm above the floor.", "",
             "1. PRINT", ""]
    for kind, coupon in COUPONS.items():
        lines.append(f"coupon_{kind}.stl - {coupon['title']}: {coupon['copies']} copies")
        lines += [f"   - {text}" for text in coupon["print"]]
        lines.append("")
    lines += ["2. SET UP",
              "   Tape a pencil on top of each stack. Put the stacks so the pencils are parallel, at the same",
              "   height, with the distance below between pencil centres. Leave room under the bar."]
    for kind, coupon in COUPONS.items():
        lines.append(f"   {kind}: " + " ".join(coupon["load"]))
    lines += ["", "3. BEND (stiffness)",
              "   Hang the strap. Read the height of the middle of the bar on a ruler standing next to it.",
              "   Hang a known weight of about HALF the expected break load (a bag with 1 L water bottles,",
              "   1 L = 1 kg). Read again within 10 seconds. The difference is deflection_mm, the weight is",
              "   deflection_kg.", "",
              "4. BREAK (strength)",
              "   Add load slowly, reaching the maximum in about 10 to 30 seconds. Luggage scale: hook it to the",
              "   strap and pull straight down. Bucket: hang it on the strap and pour water gently, then weigh",
              "   bucket + water + strap. The bar breaks, or bends more and more: the highest load is break_kg.",
              "", "Expected break load (datasheet values; anything from half to 1.5x is normal):"]
    for fid, (_, _, flat, upright, sheet) in DATASHEET.items():
        lines.append(f"   {sheet.split(' TDS')[0]:18} flat {break_kg('flat', flat):4.0f} kg, "
                     f"upright {break_kg('upright', upright):4.0f} kg")
    basic = material_for({"filament_id": "GFG00", "filament_density": 1.25})
    for pattern, density in (("gyroid", .15), ("grid", .15)):
        strength = infill_C_and_strength(basic, density, pattern)[1][0] * flexural_ratios("GFG00")[0]
        lines.append(f"   infill block, PETG Basic {100 * density:.0f} % {pattern}: {break_kg('infill', strength):.0f} kg")
    lines += ["", "5. WRITE DOWN, in results.json (one line per bar)"]
    lines += [f"   - {text}" for text in WRITE_DOWN]
    lines += ["   Set filament_id (GFG00 PETG Basic, GFG02 PETG HF, GFG50 PETG-CF, ...), nozzle_c,",
              "   layer_height_mm, and the infill pattern and density you printed. layer_time_s and fan_pct of the",
              "   upright bars can be read from Bambu Studio's preview; left at null they are estimated.",
              "   Leave untested lines at null.", "",
              "6. COMPUTE",
              "   From the program folder: python -m fdmfem.coupons fit PATH/results.json",
              "   It writes material.json (typical values) and material_design.json (cautious lower values)",
              "   next to results.json. Use either one as the material file.", "",
              "OPTIONAL: check against a real part. Add to \"parts\":",
              '   {"predicted_safety_factor": 2.1, "analysis_load_kg": 10, "break_kg": 25}', ""]
    return "\n".join(lines)


def _template():
    blank = dict.fromkeys(("break_kg", "deflection_kg", "deflection_mm", "break_offset_mm",
                           "width_mm", "thickness_mm"))
    return dict(filament_id="GFG00", nozzle_c=None, layer_height_mm=None, infill_pattern="gyroid",
                infill_density_pct=15, layer_time_s=None, fan_pct=None, bond_factor=None,
                coupons=[dict(kind=kind, **blank) for kind, c in COUPONS.items() for _ in range(c["copies"])],
                parts=[])


def export(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for kind in GEOMETRY:
        (directory / f"coupon_{kind}.stl").write_bytes(coupon_stl(kind))
    (directory / "how_to.txt").write_text(instructions(), encoding="utf-8")
    results = directory / "results.json"
    # Never overwrite measurements somebody typed in.
    if not results.exists():
        rows = ",\n    ".join(json.dumps(r) for r in _template()["coupons"])
        head = json.dumps(dict(_template(), coupons=[]), indent=2)
        results.write_text(head.replace('"coupons": []', f'"coupons": [\n    {rows}\n  ]') + "\n", encoding="utf-8")
    return directory


def fit_file(path):
    """Fit a results.json and write material.json and material_design.json next to it."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("coupons", []), list) \
            or not isinstance(data.get("parts", []), list):
        raise ValueError("results.json must be an object with 'coupons' and 'parts' lists.")
    fid = data.get("filament_id")
    custom = data.get("material_file")
    material = material_for({"filament_id": fid, "filament_density": 1.25},
                            path.parent / custom if custom else None)
    density = _number(data, "infill_density_pct", "results", 1, 100)
    settings = SimpleNamespace(
        sparse_infill_density=None if density is None else density / 100,
        sparse_infill_pattern=data.get("infill_pattern"),
        nozzle_temperature=_number(data, "nozzle_c", "results", 150, 350),
        layer_height=_number(data, "layer_height_mm", "results", .04, 1),
        layer_time_s=_number(data, "layer_time_s", "results", 1, 3600),
        fan_pct=_number(data, "fan_pct", "results", 0, 100))
    rows = data.get("coupons", []) + [dict(r, kind="part") if isinstance(r, dict) else r
                                      for r in data.get("parts", [])]
    result = fit(rows, material, settings, filament_id=fid, bond=data.get("bond_factor"))
    for key, name in (("material", "material.json"), ("design_material", "material_design.json")):
        if result[key]:
            (path.parent / name).write_text(json.dumps(result[key], indent=2), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m fdmfem.coupons", description="Filament calibration coupons.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export", help="write STL files, instructions and an empty results.json").add_argument("path")
    commands.add_parser("fit", help="compute material values from results.json").add_argument("path")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            print(f"Coupons, how_to.txt and results.json are in {export(args.path).resolve()}")
        else:
            print(report(fit_file(args.path)))
    except (OSError, ValueError) as exc:
        sys.exit(f"Calibration unavailable: {exc}")


if __name__ == "__main__":
    main()
