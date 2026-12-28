"""How printing temperature sets interlayer strength, residual stress and delamination risk.

A compact engineering model, not a thermal simulation. Sources of every constant are in thermal.json.

1. The layer below cools for one layer time before it is covered (its heat diffuses down and leaves the top).
2. The interface starts halfway between nozzle and that substrate and relaxes to the substrate (lumped bead).
3. Healing degree D = (integral of dt / weld_time(T)) ** 1/4, capped at 1, with a WLF temperature shift.
   Only ratios of D are used, so weld_time cancels unless D reaches 1.
4. Mismatch shrinkage below Tg, partly relaxed, gives the residual stress and the delamination energy.
"""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import erf, erfcx

from .materials import _DATABASE

_DATA = json.loads(Path(__file__).with_name("thermal.json").read_text(encoding="utf-8"))
_QUAD = np.r_[0.0, np.geomspace(1e-3, 30.0, 120)]  # time in bead time constants
_ETA_FLOW, _T_LAYER_CHANGE_S = 0.8, 1.5  # estimate: share of the nominal flow reached, fixed time per layer


@dataclass
class BondConditions:
    """Scalars or per-layer arrays. z_mm (layer height above the bed) is optional: without it the bed is ignored."""
    nozzle_c: object
    bed_c: object
    chamber_c: object
    fan_pct: object
    layer_height_mm: object
    line_width_mm: object
    layer_time_s: object
    z_mm: object = None


@dataclass(frozen=True)
class ThermalMaterial:
    name: str
    tg_c: float
    density: float
    cp: float
    k: float
    cte: float
    g_ic: float  # J/m2, interlayer, at coupon bonding
    full_healing: float  # strength along the road / Z coupon
    coupon: BondConditions
    weld_ref_c: float
    weld_time_s: float
    wlf_c1: float
    wlf_c2: float
    h_natural: float
    h_fan: float
    h_contact: float
    ambient_c: float
    bed_decay_mm: float
    relax: float
    gradient_share: float
    nu: float


def _first(config, key, default=None):
    raw = config.get(key)
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else None
    if raw is None or not str(raw).strip():
        return default
    return str(raw).split(",")[0].split(";")[0].strip().strip('"')


def thermal_for(config) -> ThermalMaterial:
    """Pick the thermal data by Bambu filament id, else by filament type."""
    ftype = (_first(config, "filament_type") or "").upper()
    # Presets carry filament_id, the G-code CONFIG block filament_ids.
    fid = _first(config, "filament_id") or _first(config, "filament_ids")
    name = _DATA["filament_ids"].get(fid)
    if name is None:
        for key in (ftype, ftype.split("-")[0]):
            key = _DATA["types"].get(key, key)
            if key in _DATA["materials"]:
                name = key
                break
    if name is None:
        raise ValueError(f"No thermal data for filament type {ftype or '(missing)'}. "
                         f"Supported: {', '.join(_DATA['materials'])}.")
    row = {k: v[0] for k, v in (_DATA["common"] | _DATA["materials"][name]).items()}
    coupon = {k: v[0] for k, v in _DATA["coupon_common"].items()}
    for key in [k for k in row if k.startswith("coupon_")]:
        coupon[key.removeprefix("coupon_")] = row.pop(key)
    record = _DATABASE["materials"].get(fid)  # this filament's own X-Y / Z beats the family value
    if record:
        row["full_healing"] = record["sigma_xy"] / record["sigma_z"]
    return ThermalMaterial(name=name, coupon=BondConditions(**coupon), **row)


def _arrays(cond):
    return np.broadcast_arrays(*(np.asarray(v, float) for v in (
        cond.nozzle_c, cond.bed_c, cond.chamber_c, cond.fan_pct,
        cond.layer_height_mm, cond.line_width_mm, cond.layer_time_s)))


def _env(th, chamber_c):
    # An unheated enclosure (chamber 0 in Bambu presets) still sits above room temperature.
    return np.maximum(chamber_c, th.ambient_c)


def substrate_temperature(th, cond):
    """Temperature (C) of the previous layer when the next road lands on it.

    Heat of the last layer only, diffusing into the solid below while the top surface loses heat to the air
    (surface source on a half space). Heat piling up in small parts with very short layers is ignored.
    """
    nozzle, bed, chamber, fan, h, _, time = _arrays(cond)
    base = _env(th, chamber)
    if cond.z_mm is not None:
        base = base + (bed - base) * np.exp(-np.asarray(cond.z_mm, float) / th.bed_decay_mm)
    depth = np.sqrt(th.k / (th.density * 1000 * th.cp) * np.maximum(time, 1e-3))  # m
    biot = (th.h_natural + th.h_fan * fan / 100) / th.k * depth
    excess = erf(h / 1000 / (2 * depth)) * (1 - math.sqrt(math.pi) * biot * erfcx(biot))
    return base + (nozzle - base) * excess


def _weld_rate(th, temp):
    """1 / weld time (1/s); no chain motion at or below Tg."""
    def log_shift(t):
        over = np.maximum(t - th.tg_c, 0.0)
        return -th.wlf_c1 * over / (th.wlf_c2 + over)
    return np.where(temp > th.tg_c, 10.0 ** (log_shift(th.weld_ref_c) - log_shift(temp)), 0.0) / th.weld_time_s


def healing_degree(th, cond, substrate_c=None):
    """Non-isothermal weld healing D in [0, 1]. substrate_c overrides the modelled previous-layer temperature."""
    nozzle, _, _, fan, h, w, time = _arrays(cond)
    sub = substrate_temperature(th, cond) if substrate_c is None else np.asarray(substrate_c, float)
    nozzle, fan, h, w, time, sub = np.broadcast_arrays(nozzle, fan, h, w, np.maximum(time, 1e-3), sub)
    contact = np.maximum(w - h * (1 - math.pi / 4), 0.05)  # mm
    into_layer = contact / 1000 / (1 / th.h_contact + h / 1000 / (2 * th.k))
    to_air = (th.h_natural + th.h_fan * fan / 100) * w / 1000
    tau = th.density * 1000 * th.cp * h * contact * 1e-6 / (into_layer + to_air)  # s, lumped road
    t = np.minimum(tau[..., None] * _QUAD, time[..., None])
    temp = sub[..., None] + ((nozzle - sub) / 2)[..., None] * np.exp(-t / tau[..., None])
    rate = _weld_rate(th, temp)
    total = np.sum((rate[..., 1:] + rate[..., :-1]) * np.diff(t, axis=-1), axis=-1) / 2
    total = total + np.maximum(time - tau * _QUAD[-1], 0.0) * _weld_rate(th, sub)
    return np.minimum(total, 1.0) ** 0.25


def bond_factor(th, cond):
    """Interlayer strength relative to the data-sheet Z coupon (same model evaluated at its print conditions).

    Temperature history acts through healing, layer height and width only through the contact width: a 1-D
    cooling model makes thin layers weaker, which measurements do not show (Allum et al. 2020). The healing
    gain is capped at full healing = strength along the road (data-sheet X-Y / Z).
    """
    def contact(c):
        h, w = np.asarray(c.layer_height_mm, float), np.asarray(c.line_width_mm, float)
        return np.maximum(w - h * (1 - math.pi / 4), 0.05) / w

    ref = th.coupon
    same_bead = replace(cond, layer_height_mm=ref.layer_height_mm, line_width_mm=ref.line_width_mm)
    gain = np.minimum(healing_degree(th, same_bead) / healing_degree(th, ref), th.full_healing)
    return gain * contact(cond) / contact(ref)


def residual_stress(th, cond, E_mpa, rho):
    """Relaxed residual tension (MPa) between layers, homogenized over a cell of solid fraction rho.

    Assumptions: stress builds only below Tg; a hot substrate shrinks with the new layer, except for the
    share gradient_share left by the temperature gradient through the part; viscoelastic relaxation is the
    single factor relax; the peel stress at a free edge is taken equal to the in-layer stress (upper bound).
    """
    env = _env(th, np.asarray(cond.chamber_c, float))
    drop = np.maximum(th.tg_c - env, 0.0)
    sub = np.clip(substrate_temperature(th, cond), env, np.maximum(th.tg_c, env))
    mismatch = np.maximum(drop - (1 - th.gradient_share) * (sub - env), 0.0)
    return np.asarray(E_mpa, float) * np.asarray(rho, float) * th.cte * mismatch * th.relax / (1 - th.nu)


def delamination_risk(th, cond, E_mpa, rho, footprint_mm, height_mm, bond):
    """Energy released by an edge crack between layers over the interlayer toughness.

    E_mpa solid modulus; rho mean solid fraction of the part, walls and shells included (it drives the crack,
    while the crack starts in the solid walls, so toughness is not reduced by it); footprint_mm a length or
    (x, y); bond the bond factor (scalar or array, the weakest counts). G ~ bond**2 (Wool & O'Connor 1981).
    Film formula G = (1-nu^2) sigma^2 H / (2E), H saturating at a quarter of the longest side (estimate).
    Levels: >= 0.5 is within a factor 2 of propagation, about the input uncertainty; < 0.2 leaves 5x margin.
    """
    length = float(np.max(footprint_mm))
    rho = float(np.mean(rho))
    bond = float(np.min(bond))

    def ratio(c, fill, size, height, weld):
        strain = float(np.max(residual_stress(th, c, 1.0, 1.0))) * (1 - th.nu)
        reach = size / 4 * math.tanh(height / (size / 4))
        energy = (1 + th.nu) / (2 * (1 - th.nu)) * E_mpa * fill * strain ** 2 * reach  # N/mm
        return energy / (th.g_ic / 1000 * max(weld, 0.05) ** 2)

    value = ratio(cond, rho, length, height_mm, bond)
    now = float(np.min(bond_factor(th, cond)))
    ref = th.coupon
    changes = {
        "cool substrate (long layers)": {"layer_time_s": np.minimum(cond.layer_time_s, ref.layer_time_s)},
        "high fan": {"fan_pct": np.minimum(cond.fan_pct, ref.fan_pct)},
        "low nozzle temperature": {"nozzle_c": np.maximum(cond.nozzle_c, ref.nozzle_c)},
    }
    gains = {}
    for label, change in changes.items():
        other = replace(cond, **change)
        weld = bond * float(np.min(bond_factor(th, other))) / max(now, 1e-9)
        gains[label] = value - ratio(other, rho, length, height_mm, weld)
    gains["dense infill"] = value - ratio(cond, min(rho, 0.25), length, height_mm, bond)
    gains["large or tall part"] = value - ratio(cond, rho, min(length, 50.0), min(height_mm, 10.0), bond)
    drivers = [k for k, v in sorted(gains.items(), key=lambda kv: -kv[1]) if v > 0.1 * value]
    level = "high" if value >= 0.5 else "moderate" if value >= 0.2 else "low"
    return {"energy_ratio": value, "level": level, "drivers": drivers}


def layer_time(settings, config, layer_volume_mm3):
    """Seconds per layer from volume, Bambu speeds, the volumetric limit and slow-down for cooling."""
    volume = np.asarray(layer_volume_mm3, float)
    h = settings.layer_height
    limit = float(_first(config, "filament_max_volumetric_speed", 12))
    inner = settings.inner_wall_line_width
    flows = []
    for key, width in (("outer_wall_speed", settings.outer_wall_line_width), ("inner_wall_speed", inner),
                       ("sparse_infill_speed", inner), ("internal_solid_infill_speed", inner)):
        speed = float(_first(config, key, 100))
        flows.append(min(speed * h * (width - h * (1 - math.pi / 4)), limit))
    flow = len(flows) / sum(1 / q for q in flows)
    time = volume / (flow * _ETA_FLOW) + _T_LAYER_CHANGE_S
    if _first(config, "slow_down_for_layer_cooling", "1") != "0":
        slow = float(_first(config, "slow_down_layer_time", 0))
        floor = float(_first(config, "slow_down_min_speed", 10))
        length = volume / (h * (inner - h * (1 - math.pi / 4)))
        time = np.maximum(time, np.minimum(slow, length / max(floor, 1.0) + _T_LAYER_CHANGE_S))
    return time


def fan_at(config, layer_time_s):
    """Part fan percent for a layer time (Bambu rule). A 1-D array is read as layers from the first one."""
    time = np.asarray(layer_time_s, float)
    low = float(_first(config, "fan_min_speed", 0))
    high = float(_first(config, "fan_max_speed", low))
    slow = float(_first(config, "slow_down_layer_time", 0))
    start = float(_first(config, "fan_cooling_layer_time", slow))
    if start > slow:
        fan = np.interp(time, [slow, start], [high, low])
    else:
        fan = np.where(time >= start, low, high)
    fan = np.asarray(fan, float)
    if fan.ndim == 1:
        fan[:int(float(_first(config, "close_fan_the_first_x_layers", 0)))] = 0.0
    return fan
