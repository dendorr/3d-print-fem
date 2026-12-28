"""One study: mesh -> orientation -> slicing -> thermal map of the layers -> FEM on two cell sizes -> answer.

Requests and responses are the JSON of the HTTP API (studio.py); the command line sends the same with "model"
as a file path. Coordinates in a request are CAD. Field, surface and toolpaths are in the build frame.
"""
import copy
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
import json
import math
import os
from pathlib import Path
import secrets

import numpy as np
from scipy import ndimage

from . import bambu_cli, gcode, optimize, presets, thermal
from .failure import INTERLAYER, MODES
from .fasteners import Screw, Support
from .fem import VoxelFEM
from .geometry import load_mesh, rotation_to_z, voxelize_mesh
from .holes import find_holes
from .materials import infill_C_and_strength, material_for
from .slicer import PrintSettings, slice_model
from .solver import Case, FaceLoad, HoleLoad, Supports, TorqueLoad, converged, study

CELLS = {"draft": 10_000, "standard": 25_000, "fine": 60_000}
MAX_CELLS = 100_000       # limit for an explicit voxel_mm
MIN_CELL_MM = 0.4         # about one road: finer cells hold no more information
COARSER = 1.4             # cell size ratio of the mesh check
SUPPORT_DENSITY = 0.15    # estimate: share of solid plastic in a support column
FACES = {f"{axis}{sign}": (i, 1 if sign == "+" else -1) for i, axis in enumerate("XYZ") for sign in "-+"}
_SETTINGS = {  # override: (type, low, high)
    "wall_loops": (int, 0, 20), "top_shell_layers": (int, 0, 100), "bottom_shell_layers": (int, 0, 100),
    "sparse_infill_density": (float, 0, 1), "sparse_infill_pattern": (str, 1, 40),
    "top_shell_thickness": (float, 0, 20), "bottom_shell_thickness": (float, 0, 20),
    "layer_height": (float, .04, 1), "outer_wall_line_width": (float, .1, 2), "inner_wall_line_width": (float, .1, 2),
    "nozzle_temperature": (float, 150, 350), "fan_speed": (float, 0, 100), "fan_max_speed": (float, 0, 100),
    "infill_direction": (float, -360, 360),
}
_FULL_DENSITY = ("zig-zag", "line", "concentric", "alignedrectilinear", "monotonic")
CONFIDENCE = ("This is an estimate (0.5 to 1.5 times measured break loads in published tests): keep a safety "
              "factor of 2 to 3 and break a test print.")
_BREAKS = dict(zip(MODES.values(), (
    "printed lines snap", "neighbouring lines pull apart", "layers peel apart", "layers slide over each other",
    "lines shear apart inside a layer", "plastic gets crushed", "infill tears or crushes",
    "infill layers peel apart", "infill shears", "infill layers slide over each other")))
_COOLING = {"cool substrate (long layers)": "long layers cool too much, so use less infill",
            "high fan": "lower the part fan", "low nozzle temperature": "raise the nozzle temperature",
            "dense infill": "use less infill", "large or tall part": "use an enclosure or split the part"}


class Cancelled(Exception):
    """Neither ValueError nor RuntimeError, so no solver step swallows it as its own failure."""


# ---- request ---------------------------------------------------------------------------------------------------

def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _object(value, what, required, optional=()):
    _require(isinstance(value, dict), f"Each {what} must be a JSON object.")
    unknown, missing = value.keys() - set(required) - set(optional), set(required) - value.keys()
    _require(not unknown, f"Unknown {what} field: {', '.join(sorted(map(str, unknown)))}.")
    _require(not missing, f"The {what} needs: {', '.join(sorted(missing))}.")


def _number(value, name, low=-1e9, high=1e9, kind=float):
    ok = type(value) in ((int,) if kind is int else (int, float))
    _require(ok and low <= value <= high,
             f"{name} must be {'a whole number' if kind is int else 'a number'} from {low:g} to {high:g}.")


def _vector(value, name, nonzero=True):
    _require(isinstance(value, (list, tuple)) and len(value) == 3, f"{name} needs three numbers.")
    for item in value:
        _number(item, name)
    _require(not nonzero or any(value), f"{name} must not be zero.")


def _list(value, what, most):
    _require(isinstance(value, list) and len(value) <= most, f"{what} must be a list of at most {most} items.")
    return value


def _surface(value):
    if isinstance(value, str):
        return _require(value in FACES, f"Unknown face {value!r}: use X-, X+, Y-, Y+, Z-, Z+ or two XYZ points.")
    _require(isinstance(value, list) and len(value) == 2, "A face is a name such as X- or two XYZ points in mm.")
    for point in value:
        _vector(point, "A box corner", nonzero=False)
    _require(all(a <= b for a, b in zip(*value)), "A box needs its lower corner first.")


def check_request(request, *, solving=True):
    """Validated copy of a request with its defaults. Errors are sentences a user can act on."""
    _object(request, "request", ("model", "printer", "filament", "process"),
            ("target", "custom", "material_file", "gcode", "build_direction", "supports", "cases", "settings",
             "quality", "voxel_mm"))
    req = {"target": 2.0, "custom": None, "material_file": None, "gcode": None, "build_direction": [0, 0, 1],
           "supports": [], "cases": [], "settings": {}, "quality": "standard", "voxel_mm": None} | request
    for key in ("printer", "filament", "process"):
        _require(isinstance(req[key], str) and req[key], f"Choose a {key}.")
    for key in ("model", "material_file", "gcode"):
        _require(req[key] is None or isinstance(req[key], (str, os.PathLike)), f"{key} must be a file path.")
    _require(req["model"], "Choose a model.")
    _number(req["target"], "The required safety factor", 1, 100)
    _vector(req["build_direction"], "The build direction")
    _require(req["quality"] in CELLS, "Quality is draft, standard or fine.")
    if req["voxel_mm"] is not None:
        _number(req["voxel_mm"], "The cell size", .1, 20)
    _require(req["custom"] is None or isinstance(req["custom"], dict) and req["custom"],
             "Provide a material JSON object keyed by filament ID.")
    _require(isinstance(req["settings"], dict), "Settings must be a JSON object.")
    for key, value in req["settings"].items():
        _require(key in _SETTINGS, f"Unknown print setting: {key}.")
        kind, low, high = _SETTINGS[key]
        if kind is str:
            _require(isinstance(value, str) and low <= len(value) <= high, f"{key} must be a name.")
        else:
            _number(value, key, low, high, kind)

    for support in _list(req["supports"], "Supports", 32):
        kind = support.get("type") if isinstance(support, dict) else None
        if kind == "face":
            _object(support, "face support", ("type", "face"))
            _surface(support["face"])
        elif kind == "box":
            _object(support, "box support", ("type", "box"))
            _require(isinstance(support["box"], list), "A box support needs two XYZ points in mm.")
            _surface(support["box"])
        elif kind == "table":
            _object(support, "table support", ("type",), ("face", "bonded"))
            _require(support.get("face", "Z-") in FACES, "A table support sits on one of X-, X+, Y-, Y+, Z-, Z+.")
            _require(type(support.get("bonded", False)) is bool, "bonded is true or false.")
        elif kind == "screw":
            _object(support, "screw", ("type", "hole"), ("head_diameter", "clamp_length", "head", "shank"))
            _number(support["hole"], "The hole number", 0, 10_000, int)
            for key in ("head_diameter", "clamp_length"):
                if support.get(key) is not None:
                    _number(support[key], key, .1, 1000)
            _require(support.get("head", "one_sided") in ("one_sided", "bonded", "none"),
                     "A screw head is one_sided, bonded or none.")
            _require(support.get("shank", "radial") in ("radial", "lateral"), "A screw shank is radial or lateral.")
        else:
            raise ValueError("A support type is face, screw, table or box.")
    _require(sum(s["type"] == "table" for s in req["supports"]) <= 1, "Use at most one table support.")

    for case in _list(req["cases"], "Load cases", 12):
        _object(case, "load case", ("name", "loads"), ("cycles", "R"))
        _require(isinstance(case["name"], str) and 0 < len(case["name"]) <= 80, "Name each load case.")
        if case.get("cycles") is not None:
            _number(case["cycles"], "Cycles", 1, 1e12)
        _number(case.get("R", 0), "R", -10, .999)
        for load in _list(case["loads"], "Loads", 16):
            kind = load.get("type") if isinstance(load, dict) else None
            if kind == "face":
                _object(load, "face load", ("type", "face", "force_n"))
                _surface(load["face"])
                _vector(load["force_n"], "A force")
            elif kind == "hole":
                _object(load, "hole load", ("type", "hole", "force_n"))
                _number(load["hole"], "The hole number", 0, 10_000, int)
                _vector(load["force_n"], "A force")
            elif kind == "torque":
                _object(load, "torque", ("type", "face", "moment_nm", "axis"))
                _surface(load["face"])
                _number(load["moment_nm"], "The moment", -1e6, 1e6)
                _require(load["moment_nm"], "The moment must not be zero.")
                _vector(load["axis"], "The torque axis")
            else:
                raise ValueError("A load type is face, hole or torque.")
        _require(case["loads"], f"{case['name']}: add at least one load.")
    if solving:
        _require(req["supports"], "Nothing holds the part: add a clamped face, a screw or a support.")
        _require(req["cases"], "Add at least one load case.")
    return req


# ---- one design: mesh, orientation, slicing and layer temperatures ---------------------------------------------

@lru_cache(maxsize=2)
def _load(path, stamp):
    return load_mesh(path)


@lru_cache(maxsize=2)
def _holes(path, stamp):
    return find_holes(_load(path, stamp))


@lru_cache(maxsize=3)  # parsed plates: a repeated study does not parse its G-code again
def _file(path, stamp):
    return gcode.load_print(path)


def _stamp(path):
    info = os.stat(path)
    return info.st_mtime_ns, info.st_size


def _value(config, key, default=0.0):
    raw = config.get(key)
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else None
    try:
        return float(str(raw).split(",")[0].split(";")[0].strip().strip('"').rstrip("%"))
    except ValueError:
        return default


def _bed_c(config):
    for name in (str(config.get("curr_bed_type", "")).strip('"'), *bambu_cli._BEDS):
        if name in bambu_cli._BEDS and (temperature := _value(config, bambu_cli._BEDS[name])) > 0:
            return temperature
    return 0.0


def _overrides(preset, settings, config):
    """(process, filament) Studio keys in which `settings` differs from the named presets."""
    process, filament = presets.changes(preset, settings, config)
    if "nozzle_temperature" in filament:  # keep the preset's first-layer offset
        offset = _value(config, "nozzle_temperature_initial_layer",
                        preset.nozzle_temperature) - preset.nozzle_temperature
        text = f"{settings.nozzle_temperature + offset:g}"
        current = config.get("nozzle_temperature_initial_layer", config["nozzle_temperature"])
        filament["nozzle_temperature_initial_layer"] = ([text] * len(current) if isinstance(current, list) else text)
    return process, filament


def _solid(sm):
    rho = sm.settings.sparse_infill_density if sm.rho_inf is None else sm.rho_inf
    return sm.f_wall + sm.f_shell + sm.f_inf * rho


def _in_box(points, box):
    centre, half = np.asarray(box["center_mm"], float), np.asarray(box["size_mm"], float) / 2
    return np.all(np.abs(points - centre) <= half, axis=1)


def _window(printed, vm):
    """The print restricted to the footprint of a sub-grid, so that roads outside are not piled on its border."""
    seg = printed._seg
    low = vm.origin - printed.offset
    high = low + np.array(vm.mask.shape) * vm.spacing
    start = np.stack((seg["x0"], seg["y0"]))
    step = np.stack((seg["x1"], seg["y1"])) - start
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (low[:2, None] - start) / step, (high[:2, None] - start) / step
    flat, within = step == 0, (start >= low[:2, None]) & (start <= high[:2, None])
    enter = np.where(flat, np.where(within, -np.inf, np.inf), np.minimum(a, b)).max(axis=0)
    leave = np.where(flat, np.where(within, np.inf, -np.inf), np.maximum(a, b)).min(axis=0)
    t0, t1 = np.clip(enter, 0, 1), np.clip(leave, 0, 1)
    top = printed._tops[seg["layer"]]
    keep = (t1 > t0) & (top > low[2]) & (top - printed.layer_height[seg["layer"]] < high[2])
    part = copy.copy(printed)
    part._seg = {name: values[keep] for name, values in seg.items()}
    for row, axis in enumerate("xy"):
        part._seg[f"{axis}0"] = (start[row] + step[row] * t0)[keep]
        part._seg[f"{axis}1"] = (start[row] + step[row] * t1)[keep]
    part._volume = printed._volume[keep] * (t1 - t0)[keep]
    return part


class Design:
    """The part printed one way. `settings`, `direction` and `modifiers` default to what the request asks."""

    def __init__(self, catalog, req, workdir, *, settings=None, direction=None, modifiers=()):
        self.config = catalog.settings(req["printer"], req["filament"], req["process"])
        self.material = self._material(req, workdir)
        self.path = os.fspath(req["model"])
        self.stamp = _stamp(self.path)
        self.triangles = _load(self.path, self.stamp)
        direction = req["build_direction"] if direction is None else direction
        self.R = rotation_to_z(direction)
        build = self.triangles @ self.R.T
        self.build = build
        self.low, self.high = build.reshape(-1, 3).min(0), build.reshape(-1, 3).max(0)
        t = self.triangles
        self.volume = abs(np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2]))) / 6
        _require(self.volume > 0 and np.all(self.high > self.low), "The part must be a closed solid with a volume.")
        size, room = self.high - self.low, catalog.volume(req["printer"])
        _require(np.all(size <= np.asarray(room) + 1e-5),
                 f"Part {size.round(2)} mm exceeds the usable volume {room} mm in this orientation.")
        self.warnings = []

        sliced_file = _file(os.fspath(req["gcode"]), _stamp(req["gcode"])) if req["gcode"] else None
        self.preset = PrintSettings.from_bambu(self.config)
        base = sliced_file.settings() if sliced_file else self.preset
        if settings is None:
            settings = replace(base, **req["settings"])
        settings = replace(settings, build_direction=tuple(map(float, direction)))
        use_file = (sliced_file is not None and np.allclose(direction, req["build_direction"])
                    and replace(settings, build_direction=base.build_direction) == base)
        if sliced_file is not None and not use_file:
            self.warnings.append("Your sliced file was not used for this run: the settings or the orientation "
                                 "differ from it.")
        if (not use_file and settings.sparse_infill_density >= 1
                and settings.sparse_infill_pattern not in _FULL_DENSITY):
            self.warnings.append(f"Studio cannot slice {settings.sparse_infill_pattern} infill at 100%: "
                                 "zig-zag is used.")
            settings = replace(settings, sparse_infill_pattern="zig-zag")
        if 0 < settings.sparse_infill_density < 0.05:
            self.warnings.append("Infill below 5% is computed as 5%.")
        self.settings, self.workdir, self.file = settings, Path(workdir), sliced_file if use_file else None

        if use_file:
            self.source = "file"
        elif bambu_cli.available():
            self.source = "bambu"
        else:
            self.source = "nominal"
            self.warnings.append("Bambu Studio was not found: walls, skins and infill are approximated, layer times "
                                 "and fan are estimated and support material is not included.")
        self.print = self._slice(settings)
        process, filament = _overrides(self.preset, settings, self.config)
        self.effective = self.print.config if self.print else {**self.config, **process, **filament}
        self.reinforced = []
        for box in modifiers:
            other = replace(settings, wall_loops=box["wall_loops"],
                            sparse_infill_density=box["sparse_infill_density"])
            self.reinforced.append((box, other, self._slice(other)))
        self.layers = self.thermal = None

    def _material(self, req, workdir):
        if req["custom"] is None:
            return material_for(self.config, req["material_file"])
        path = Path(workdir) / f"material-{secrets.token_hex(6)}.json"
        try:
            path.write_text(json.dumps(req["custom"], allow_nan=False), encoding="utf-8")
            return material_for(self.config, path)
        finally:
            path.unlink(missing_ok=True)

    def _slice(self, settings):
        """The aligned G-code of one design, None without a slicer."""
        if self.file is not None and settings == self.settings:
            return copy.copy(self.file).align(self.build)
        if not bambu_cli.available():
            return None
        process, filament = _overrides(self.preset, settings, self.config)
        path = bambu_cli.slice_part(self.build, self.config, self.workdir / "slices", {**process, **filament})
        return copy.copy(_file(str(path), _stamp(path))).align(self.build)

    # grids

    def mesh(self, h):
        count = np.ceil((self.high - self.low) / h - 1e-9).astype(int) + 4
        _require(np.prod(count) <= 10_000_000, "The part is too large or too thin for this cell size.")
        return voxelize_mesh(self.triangles, self.R, float(h), grid=(self.low - 2 * h, count))

    def snap(self, h):
        """A cell size near h with whole cells across the thinnest side of the part."""
        thin = float((self.high - self.low).min())
        return thin / round(thin / h) if h <= thin < 20 * h else h

    def grid(self, req):
        if req["voxel_mm"] is not None:
            vm = self.mesh(req["voxel_mm"])
            _require(vm.mask.sum() <= MAX_CELLS, f"More than {MAX_CELLS} cells: use a larger cell size.")
        else:
            cap = CELLS[req["quality"]]
            h = max((self.volume / cap) ** (1 / 3), MIN_CELL_MM)
            vm = self.mesh(self.snap(h))
            while vm.mask.sum() > 1.1 * cap:
                h *= 1.06
                vm = self.mesh(self.snap(h))
        _require(vm.mask.any(), "No solid cells: the part is thinner than the mesh. Set a smaller cell size.")
        return vm

    def coarser(self, vm):
        h = vm.spacing[0] * COARSER
        snapped = self.snap(h)
        return self.mesh(snapped if snapped > 1.15 * vm.spacing[0] else h)

    def submesh(self, coarse, planes, box, spacing):
        """Finer grid over a CAD box, aligned with the coarse one."""
        corners = np.array(list(product(*np.transpose(box)))) @ self.R.T
        spacing = np.asarray(spacing, float)
        origin = coarse.origin + np.floor((corners.min(0) - coarse.origin) / spacing) * spacing
        count = np.ceil((corners.max(0) - origin) / spacing - 1e-9).astype(int)
        dz = None if math.isclose(spacing[0], spacing[2]) and coarse.layer_mm is None else float(spacing[2])
        fine = voxelize_mesh(self.triangles, self.R, float(spacing[0]), grid=(origin, count), layer_mm=dz)
        if planes:
            # At a face that holds or loads the part the fine grid keeps the coarse voxels, so that the
            # flat selection box finds the same faces on both.
            centres = fine.centers_build(np.indices(fine.mask.shape).reshape(3, -1).T)
            cell = np.floor((centres - coarse.origin) / coarse.spacing).astype(int)
            known = np.all((cell >= 0) & (cell < coarse.mask.shape), axis=1)
            copied = np.zeros(len(cell), bool)
            copied[known] = coarse.mask[tuple(cell[known].T)]
            mask = fine.mask.ravel()
            for axis, plane, side in planes:
                near = (plane - centres[:, axis]) * side < coarse.spacing[axis]
                mask[near] = copied[near]
        return fine

    # slicing on a grid and layer temperatures

    def _fill(self, vm, settings, printed, window):
        if printed is None:
            sm = slice_model(vm, settings, self.material)
            sm.rho_inf = np.full(len(sm.idx), settings.sparse_infill_density)
        else:
            # The whole part has already matched; in a small box the skin alone is a larger share.
            sm = (_window(printed, vm).sliced_model(vm, settings, self.material, misfit=0.15) if window
                  else printed.sliced_model(vm, settings, self.material))
        # No roads there (gaps in solid cells, 0 % infill): the solver would judge it as 5 % infill. Under its
        # 2 % sliver threshold it keeps a trace of stiffness and cannot be the thing that breaks.
        sm.f_inf = np.where(sm.rho_inf < 0.025, np.minimum(sm.f_inf, 0.01), sm.f_inf)
        return sm

    def sliced(self, vm, window=False):
        """SlicedModel on vm, with the reinforced boxes and the weld of the layers each cell spans."""
        sm = self._fill(vm, self.settings, self.print, window)
        self.changes = []
        for box, settings, printed in self.reinforced:
            other = self._fill(vm, settings, printed, window)
            inside = _in_box(vm.to_cad(vm.centers_build(sm.idx)), box)
            self.changes.append((_solid(other) - _solid(sm), inside, other, printed))
            for name in ("f_wall", "f_shell", "f_inf", "tdir", "rho_inf"):
                value = getattr(sm, name).copy()
                value[inside] = getattr(other, name)[inside]
                setattr(sm, name, value)
        if self.layers is not None:
            self._weld(sm)
        return sm

    def heat(self, sm):
        """Temperature history of every layer -> bond strength and residual stress, then mass and time."""
        printed, s = self.print, self.settings
        if printed is not None:
            z, h, time = printed.layer_top, printed.layer_height, printed.layer_time_s
            fan, nozzle, above = printed.fan_pct, printed.nozzle_c, z - printed.offset[2]
        else:
            count = max(1, int(math.ceil((self.high[2] - self.low[2]) / s.layer_height - 1e-6)))
            above = s.layer_height * np.arange(1, count + 1)
            z, h = self.low[2] + above, np.full(count, s.layer_height)
            level = np.bincount(sm.idx[:, 2], _solid(sm), sm.vm.mask.shape[2]) * sm.vm.spacing[0] * sm.vm.spacing[1]
            k = np.floor((z - h / 2 - sm.vm.origin[2]) / sm.vm.spacing[2]).astype(int)
            volume = level[np.clip(k, sm.idx[:, 2].min(), sm.idx[:, 2].max())] * h
            time = thermal.layer_time(s, self.effective, volume)
            fan = thermal.fan_at(self.effective, time)
            nozzle = np.full(count, s.nozzle_temperature)
            nozzle[0] = _value(self.effective, "nozzle_temperature_initial_layer", s.nozzle_temperature)
        bond, residual, risk = np.ones(len(z)), np.zeros(len(z)), None
        try:
            th = thermal.thermal_for(self.effective)
        except ValueError as error:
            self.warnings.append(f"{error} Layers are taken as welded like the data sheet, without residual stress.")
        else:
            cond = thermal.BondConditions(
                nozzle_c=nozzle, bed_c=_bed_c(self.effective),
                chamber_c=_value(self.effective, "chamber_temperatures"), fan_pct=fan, layer_height_mm=h,
                line_width_mm=s.inner_wall_line_width, layer_time_s=time, z_mm=above)
            bond = np.asarray(thermal.bond_factor(th, cond), float)
            residual = np.asarray(thermal.residual_stress(th, cond, self.material.E_xy, 1.0), float)
            size = self.high - self.low
            risk = thermal.delamination_risk(th, cond, self.material.E_xy, float(_solid(sm).mean()),
                                             (size[0], size[1]), size[2], bond)
        self.layers = dict(z=np.asarray(z, float), h=np.asarray(h, float), bond=bond, residual=residual)
        rows = zip(above, time, fan, nozzle, bond, residual)
        self.thermal = dict(
            bond_min=float(bond.min()), bond_mean=float(bond.mean()), weakest_layer=int(bond.argmin()),
            residual_max_mpa=float(residual.max()), risk=risk,
            layers=[dict(z=round(float(a), 4), time_s=round(float(t), 2), fan=round(float(f), 1),
                         nozzle_c=round(float(n), 1), bond=round(float(b), 4), residual_mpa=round(float(r), 4))
                    for a, t, f, n, b, r in rows])

        if printed is not None:
            mass, support, seconds = printed.mass_g, printed.support_g, printed.print_time_s
        else:
            mass, support, seconds = sm.mass_g, 0.0, float(np.sum(time))
        # A reinforced box is charged with its share of the material a second slicing adds everywhere.
        base_mass, base_seconds = mass, seconds
        for extra, inside, other, other_print in self.changes:
            share = extra[inside].sum() / extra.sum() if abs(extra.sum()) > 1e-9 else inside.mean()
            share = float(np.clip(share, 0, 1))
            more = other_print.mass_g if other_print else other.mass_g
            mass += share * (more - base_mass)
            seconds += share * ((other_print.print_time_s if other_print else base_seconds * more / base_mass)
                                - base_seconds)
        self.mass_g, self.support_g, self.print_time_s = float(mass), float(support), float(seconds)
        self.support_estimate_g = sm.support_mm3 * self.material.density / 1000 * SUPPORT_DENSITY
        if not support and self.support_estimate_g > max(0.5, 0.03 * mass):
            self.warnings.append(f"Parts of the print overhang: it needs about {self.support_estimate_g:.1f} g of "
                                 "support (estimate) that is not sliced here. Turn supports on in Studio.")
        self._weld(sm)

    def _weld(self, sm):
        """A cell spanning several layers takes its weakest bond and largest residual stress."""
        vm, layers = sm.vm, self.layers
        dz, top, bottom = vm.spacing[2], layers["z"], layers["z"] - layers["h"]
        levels, where = np.unique(sm.idx[:, 2], return_inverse=True)
        bond, residual = np.empty(len(levels)), np.empty(len(levels))
        for i, k in enumerate(levels):
            low = vm.origin[2] + k * dz
            hit = np.flatnonzero((top > low + 1e-6) & (bottom < low + dz - 1e-6))
            if not len(hit):
                hit = [np.abs((top + bottom) / 2 - low - dz / 2).argmin()]
            bond[i], residual[i] = layers["bond"][hit].min(), layers["residual"][hit].max()
        # Homogenized infill carries the same fraction of its strength as solid plastic does; scaled by density
        # alone, thin infill would be prestressed past its strength and "break" unloaded.
        # shortcut: one stress per cell, so walls sharing a cell with infill lose up to the residual (~2 MPa);
        # pass it per phase if solver.py ever takes it.
        density = np.clip(np.round(sm.rho_inf * 20) / 20, 0.05, 1.0)  # as the solver rounds it
        pattern = sm.settings.sparse_infill_pattern
        levels, at = np.unique(density, return_inverse=True)
        along_z = np.array([infill_C_and_strength(self.material, r, pattern, 1.0, 1.0)[1][4] for r in (*levels, 1.0)])
        share = np.where(sm.f_inf > 0.02, (along_z[:-1] / along_z[-1])[at.ravel()], 1.0)
        sm.bond, sm.residual_mpa = bond[where.ravel()], residual[where.ravel()] * share

    # supports and loads

    def boundary(self, req, vm, sm):
        """solver Supports and Cases for this grid, and the flat faces they use."""
        faces = VoxelFEM(sm.idx, vm.spacing, vm.origin).exposed_faces()
        normal, centre = faces["normal"] @ vm.R, faces["center"] @ vm.R
        planes = set()

        def box(face):
            if not isinstance(face, str):
                return face
            axis, side = FACES[face]
            outward = normal[:, axis] * side > 0.5
            reach = centre[outward, axis] * side
            aligned = np.abs(vm.R[:, axis]).max() > 0.999
            # An oblique build direction turns a flat face into a staircase: take one cell of depth then.
            chosen = centre[outward][reach >= reach.max() - (1e-3 if aligned else 1.0) * vm.spacing.min()]
            if aligned:
                k = int(np.abs(vm.R[:, axis]).argmax())
                sign = float(np.sign(vm.R[k, axis]))
                planes.add((k, float(reach.max() * side * sign), side * sign))
            return [(chosen.min(0) - 1e-6).tolist(), (chosen.max(0) + 1e-6).tolist()]

        def hole(number):
            found = _holes(self.path, self.stamp)
            _require(number < len(found), f"Hole {number} does not exist: the part has {len(found)} holes.")
            return found[number]

        boxes, screws, table = [], [], None
        for support in req["supports"]:
            kind = support["type"]
            if kind == "face":
                boxes.append(box(support["face"]))
            elif kind == "box":
                boxes.append(support["box"])
            elif kind == "table":
                axis, side = FACES[support.get("face", "Z-")]
                table = Support(tuple(-side * float(i == axis) for i in range(3)), support.get("bonded", False))
            else:
                screws.append(Screw(hole(support["hole"]), support.get("head_diameter"), support.get("clamp_length"),
                                    support.get("head", "one_sided"), support.get("shank", "radial"),
                                    f"screw in hole {support['hole']}"))
        cases = []
        for case in req["cases"]:
            applied = []
            for load in case["loads"]:
                if load["type"] == "face":
                    applied.append(FaceLoad(box(load["face"]), tuple(load["force_n"])))
                elif load["type"] == "hole":
                    applied.append(HoleLoad(hole(load["hole"]), tuple(load["force_n"])))
                else:
                    applied.append(TorqueLoad(box(load["face"]), load["moment_nm"] * 1000, tuple(load["axis"])))
            cases.append(Case(case["name"], applied, case.get("cycles"), float(case.get("R", 0))))
        return Supports(tuple(boxes), tuple(screws), table), cases, sorted(planes)


# ---- solving and answering -------------------------------------------------------------------------------------

def _ticker(progress, cancelled):
    def tick(text, fraction):
        if cancelled is not None and cancelled():
            raise Cancelled("Calculation cancelled.")
        if progress is not None:
            progress(text, round(float(fraction), 3))
    return tick


def _part_of(tick, start, share):
    return lambda text, fraction: tick(text, start + share * fraction)


def _solve(design, req, vm, sm, tick, fraction, with_field=False, warm=None):
    supports, cases, planes = design.boundary(req, vm, sm)

    def refine(box, spacing):
        tick("Refining around the screws and the weak spot", fraction)
        return design.sliced(design.submesh(vm, planes, box, spacing), window=True)

    return study(sm, design.settings, design.material, supports, cases, with_field=with_field, warm=warm,
                 refine=refine)


def _thin_share(mask):
    """Share of the cells in sections less than three cells thick."""
    thick = ndimage.binary_opening(np.pad(mask, 1), np.ones((3, 3, 3), bool))[1:-1, 1:-1, 1:-1]
    return 1 - (thick & mask).sum() / mask.sum()


def _prepare(catalog, req, workdir, tick, **design):
    tick("Slicing the part", 0.02)
    design = Design(catalog, req, workdir, **design)
    tick("Placing the printed roads on the mesh", 0.15)
    vm = design.grid(req)
    sm = design.sliced(vm)
    tick("Temperature history of the layers", 0.22)
    design.heat(sm)
    return design, vm, sm


def _run(catalog, req, workdir, tick, *, with_field, **design):
    """(response, design, coarse cell size) of one validated request."""
    design, vm, sm = _prepare(catalog, req, workdir, tick, **design)
    warnings = list(design.warnings)
    thin = _thin_share(vm.mask)
    if thin > 0.05:
        warnings.append(f"{thin:.0%} of the part is in sections less than 3 cells thick ({vm.spacing[0]:.2f} mm "
                        "cells): bending there is approximate. Use a finer quality or a smaller cell size.")
    coarse, failed, coarse_h = None, None, vm.spacing[0] * COARSER
    tick("Solving on coarse cells", 0.28)    # first, because it tells the fine mesh where the supports touch
    try:
        coarse_vm = design.coarser(vm)
        coarse_h = coarse_vm.spacing[0]
        coarse_sm = design.sliced(coarse_vm)
        coarse = _solve(design, req, coarse_vm, coarse_sm, tick, 0.4)
    except (ValueError, RuntimeError) as error:
        failed = error
    tick(f"Solving {len(sm.idx)} cells", 0.5)
    warm = coarse and dict(solutions=coarse.warm["solutions"], fem=coarse.warm["fem"])
    fine = _solve(design, req, vm, sm, tick, 0.75, with_field, warm)
    warnings += fine.warnings
    info = [f"Mesh: {vm.spacing[0]:.2f} mm cells ({len(sm.idx)})", *fine.info]
    studies = [fine]
    if coarse:
        studies.append(coarse)
        info.insert(1, f"Checked with {coarse_h:.2f} mm cells ({len(coarse_sm.idx)})")
        warnings += [f"Coarse mesh check: {w}" for w in coarse.warnings if w not in fine.warnings]
    else:
        warnings.append(f"The second mesh size could not be solved ({failed}), so the number has no mesh check.")
    result = _summary(design, req, studies)
    response = dict(study=secrets.token_urlsafe(12), rotation=design.R.tolist(), result=result,
                    thermal=design.thermal, slicing=dict(source=design.source, layers=len(design.layers["z"])),
                    settings=asdict(design.settings), info=info, warnings=list(dict.fromkeys(warnings)),
                    field=fine.field)
    tick("Done", 1.0)
    return response, design, coarse_h


def _amount(value):
    return f"{value:.0f}" if value >= 100 else f"{value:.3g}"


def _break_load(case, safety):
    forces = [np.asarray(load["force_n"], float) for load in case["loads"] if "force_n" in load]
    moments = [abs(load["moment_nm"]) for load in case["loads"] if "moment_nm" in load]
    if forces and not moments:
        total, each = np.linalg.norm(sum(forces)), sum(map(np.linalg.norm, forces))
        return f"{_amount(safety * (total if total > 0.01 * each else each))} N"
    if len(moments) == 1 and not forces:
        return f"{_amount(safety * moments[0])} Nm"
    return f"{_amount(safety)} x the applied loads"


def _summary(design, req, studies):
    fine = studies[0]
    lowest = [min(c.safety_factor for c in s.cases) for s in studies]
    judged = converged(lowest) if len(studies) > 1 else dict(spread_pct=None, reliable=False)
    cases = []
    for i, asked in enumerate(req["cases"]):
        each = [s.cases[i] for s in studies]
        safety = min(c.safety_factor for c in each)
        life = [c.cycles_to_failure for c in each if c.cycles_to_failure is not None]
        scale = [c.fatigue_scale for c in each if c.fatigue_scale is not None]
        cases.append(dict(name=each[0].name, safety_factor=safety, break_load=_break_load(asked, safety),
                          mode=each[0].mode, critical_point_mm=list(each[0].critical_point_mm),
                          cycles_to_failure=min(life, default=None), fatigue_scale=min(scale, default=None)))
    governing = int(np.argmin([c["safety_factor"] for c in cases]))
    worst, shown = fine.cases[governing], cases[governing]
    safety = shown["safety_factor"]
    short = [c for c in cases if c["fatigue_scale"] is not None and c["fatigue_scale"] < 1]
    result = dict(
        safety_factor=safety, safety_range=[min(lowest), max(lowest)], spread_pct=judged["spread_pct"],
        reliable=judged["reliable"], meets_target=bool(safety >= req["target"] and not short),
        interlayer_safety_factor=min(s.cases[governing].interlayer_safety_factor for s in studies),
        mode=worst.mode, interlayer=worst.mode in {MODES[i] for i in INTERLAYER}, phase=worst.phase,
        critical_point_mm=list(worst.critical_point_mm), crack_normal=list(worst.crack_normal),
        displacement_mm=worst.displacement_mm, mass_g=design.mass_g, support_g=design.support_g,
        print_time_s=design.print_time_s, governing=governing, cases=cases)
    result["explanation"] = _explain(result, req, design.thermal, short)
    return result


def _explain(result, req, heat, short):
    """What breaks, where and at which load; the most useful next step; how far to trust it."""
    x, y, z = (round(v) + 0 for v in result["critical_point_mm"])
    where = {"wall": " in the walls", "shell": " in the solid top or bottom"}.get(result["phase"], "")
    case = result["cases"][result["governing"]]
    first = (f"Expected first break: the {_BREAKS[result['mode']]}{where} near X {x}, Y {y}, Z {z} mm, "
             f"at about {case['break_load']} ({result['safety_factor']:.2g} times what you apply).")
    risk = heat["risk"]
    if not result["reliable"]:
        gap = ("the check on a second mesh size failed" if result["spread_pct"] is None
               else f"the two mesh sizes differ by {result['spread_pct']:.0f}%")
        second = f"Treat that number as rough, because {gap}: try a finer quality."
    elif short:
        second = (f"Under repeated loading it would last about {short[0]['cycles_to_failure']:.2g} cycles, fewer than "
                  "you asked, so lower the load or strengthen that spot.")
    elif not result["meets_target"]:
        if result["interlayer"]:
            step = "turn the part on the plate so the layers run along the load there"
        elif result["phase"] == "infill":
            step = "add walls around that spot or more infill there"
        else:
            step = "add walls or thicken that section"
        second = f"That is below your target of {req['target']:g}: {step}, or let Optimize try it."
    elif risk and risk["level"] != "low":
        advice = next((_COOLING[d] for d in risk["drivers"] if d in _COOLING), "watch the first print for lifting")
        second = (f"It meets your target, but there is a {risk['level']} risk of layers splitting as it cools: "
                  f"{advice}.")
    else:
        second = f"It meets your target of {req['target']:g}."
    return f"{first} {second} {CONFIDENCE}"


# ---- entry points ----------------------------------------------------------------------------------------------

def run(catalog, request, *, workdir, progress=None, cancelled=None, keep=None):
    """Analyse one request. keep(study_id, design) lets the caller hold on to the slicing for the viewer."""
    req = check_request(request)
    response, design, _ = _run(catalog, req, workdir, _ticker(progress, cancelled), with_field=True)
    if keep is not None:
        keep(response["study"], design)
    return response


def slice_study(catalog, request, *, workdir, progress=None, cancelled=None, keep=None):
    """Layers, temperatures, mass and time without any FEM."""
    req = check_request(request, solving=False)
    tick = _ticker(progress, cancelled)
    design, _, _ = _prepare(catalog, req, workdir, tick)
    response = dict(study=secrets.token_urlsafe(12), rotation=design.R.tolist(),
                    slicing=dict(source=design.source, layers=len(design.layers["z"])), thermal=design.thermal,
                    settings=asdict(design.settings), mass_g=design.mass_g, support_g=design.support_g,
                    print_time_s=design.print_time_s, info=[], warnings=design.warnings)
    if keep is not None:
        keep(response["study"], design)
    tick("Done", 1.0)
    return response


def compare(catalog, request, *, workdir, progress=None, cancelled=None):
    """The same study for several setting changes: request["variants"] is a list of settings objects."""
    _require(isinstance(request, dict), "Expected a JSON object.")
    base = dict(request)
    variants = base.pop("variants", None)
    _require(isinstance(variants, list) and 0 < len(variants) <= 12
             and all(isinstance(v, dict) for v in variants), "Give 1 to 12 variants, each an object of settings.")
    _require(isinstance(base.get("settings", {}), dict), "Settings must be a JSON object.")
    requests = [check_request(base | {"settings": base.get("settings", {}) | v}) for v in variants]
    tick = _ticker(progress, cancelled)
    rows = []
    for i, req in enumerate(requests):
        out = _run(catalog, req, workdir, _part_of(tick, i / len(requests), 1 / len(requests)), with_field=False)[0]
        rows.append({key: out[key] for key in ("settings", "result", "thermal", "warnings")})
    return dict(rows=rows)


def optimize_study(catalog, request, *, workdir, progress=None, cancelled=None):
    """Lightest settings reaching the target, searched on the coarse cell size and verified on the full mesh.

    A local box takes the voxel fractions of a second, reinforced slicing inside it; layer times and
    temperatures stay those of the base slicing and mass and time are apportioned by added material.
    """
    req = check_request(request)
    tick = _ticker(progress, cancelled)
    baseline, design, search_h = _run(catalog, req, workdir, _part_of(tick, 0, 0.2), with_field=False)
    limits = optimize.limits_from(design.config)
    spread = baseline["result"]["spread_pct"]
    if spread is not None:
        limits["spread"] = min(max(spread / 100, 0.02), 0.5)
    search = req | {"voxel_mm": float(search_h)}
    state = dict(count=0, fraction=0.2, text="Searching")

    def evaluate(settings, build_direction, modifiers):
        state["count"] += 1
        state["fraction"] = 0.2 + 0.6 * min(state["count"] / optimize.MAX_EVALUATIONS, 1)
        tick(state["text"], state["fraction"])
        inner = lambda text, fraction: tick(state["text"], state["fraction"])
        trial, vm, sm = _prepare(catalog, search, workdir, inner, settings=settings, direction=build_direction,
                                 modifiers=modifiers)
        solved = _solve(trial, search, vm, sm, inner, 0)
        worst = solved.cases[solved.governing]
        return dict(safety_factor=worst.safety_factor, mass_g=trial.mass_g,
                    support_g=trial.support_g or trial.support_estimate_g, print_time_s=trial.print_time_s,
                    bond_min=trial.thermal["bond_min"], residual_mpa=trial.thermal["residual_max_mpa"],
                    critical_point_mm=list(worst.critical_point_mm), mode=worst.mode)

    out = optimize.optimize(evaluate, design.settings, limits, req["target"],
                            progress=lambda text: state.update(text=text))
    best = out["recommended"]
    settings = PrintSettings(**best["settings"])
    same = (not best["modifiers"] and np.allclose(best["build_direction"], req["build_direction"])
            and replace(settings, build_direction=design.settings.build_direction) == design.settings)
    checked = baseline if same else _run(catalog, req, workdir, _part_of(tick, 0.8, 0.2), with_field=False,
                                         settings=settings, direction=best["build_direction"],
                                         modifiers=best["modifiers"])[0]
    out["verified"] = {name: {key: response[key] for key in ("result", "thermal", "rotation", "warnings")}
                       for name, response in (("baseline", baseline), ("recommended", checked))}
    result = checked["result"]
    if out["reached"] and not result["meets_target"]:
        out["warnings"].append(f"Verified on the finer mesh the recommended design reaches only "
                               f"{result['safety_factor']:.2f}, short of the target.")
    out["advice"] = None if result["meets_target"] else out["advice"] or result["explanation"]
    out["reached"] = result["meets_target"]
    out["with_margin"] = bool(result["meets_target"] and result["reliable"]
                              and result["safety_factor"] >= out["required"])
    process, filament = _overrides(design.preset, settings, design.config)
    out["presets"] = dict(process=presets.process_json(design.config, process, version=catalog.version),
                          filament=presets.filament_json(design.config, filament, version=catalog.version))
    tick("Done", 1.0)
    return out
