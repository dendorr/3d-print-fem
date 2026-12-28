"""Read Bambu Studio G-code (.gcode or .gcode.3mf): roads, layers, times, fan and temperature.

Verified on Bambu Studio 02.08: HEADER_BLOCK and CONFIG_BLOCK comments, then one "; CHANGE_LAYER" per layer
with "; Z_HEIGHT:" (layer top) and "; LAYER_HEIGHT:"; "; FEATURE:" and "; LINE_WIDTH:" describe the roads.
The start G-code uses absolute E, the layers relative E (M83). Arcs are G2/G3 with I J. Wipes extrude
negative E. Coordinates are plate coordinates until align() is called.
"""
from __future__ import annotations

from array import array
import base64
import io
import math
import re
import zipfile

import numpy as np
from scipy import ndimage

from .geometry import voxelize_mesh
from .slicer import PrintSettings, SlicedModel, build_height_mm, support_area_mm2

# The first six ids are the viewer's feature list; OTHER (brim, skirt, tower) is weighed but not drawn.
OUTER, INNER, SOLID, SPARSE, BRIDGE, SUPPORT, OTHER = range(7)
VIEW_FEATURES = ["outer", "inner", "solid", "sparse", "bridge", "support"]
_PART = (OUTER, INNER, SOLID, SPARSE, BRIDGE)
# Role names found in Bambu Studio 02.08.
_ROLES = {
    "Outer wall": OUTER, "Overhang wall": OUTER, "Inner wall": INNER, "Sparse infill": SPARSE,
    "Internal solid infill": SOLID, "Top surface": SOLID, "Bottom surface": SOLID, "Gap infill": SOLID,
    "Floating vertical shell": SOLID, "Ironing": SOLID, "Bridge": BRIDGE, "Support": SUPPORT,
    "Support interface": SUPPORT, "Support transition": SUPPORT, "Support ironing": SUPPORT,
    "Brim": OTHER, "Skirt": OTHER, "Prime tower": OTHER, "Custom": OTHER, "Flush": OTHER,
    "Multiple": OTHER, "Undefined": OTHER,
}
_COLUMNS = ("x0", "y0", "x1", "y1", "z", "h", "width", "role", "e", "fan", "temp")


def _guess_role(name):
    low = name.lower()
    for words, role in ((("support",), SUPPORT), (("wall", "perimeter"), INNER), (("sparse",), SPARSE),
                        (("bridge",), BRIDGE), (("infill", "surface", "shell", "solid"), SOLID)):
        if any(word in low for word in words):
            return role
    return OTHER


def _number(value, default):
    try:
        return float(str(value).split(",")[0].strip().strip('"').rstrip("%"))
    except ValueError:
        return default


def _duration(text):
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    return float(sum(int(n) * units[u] for n, u in re.findall(r"(\d+)\s*([dhms])", str(text).split(";")[0])))


def _open(path):
    if zipfile.is_zipfile(path):
        archive = zipfile.ZipFile(path)
        names = sorted(n for n in archive.namelist() if re.search(r"plate_\d+\.gcode$", n))
        if not names:
            raise ValueError("The 3MF holds no sliced plate. Export a .gcode.3mf from Bambu Studio.")
        return io.TextIOWrapper(archive.open(names[0]), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _parse(lines):
    """Stream the file once. Returns header, config, segment table, seconds per Z and purged filament mm."""
    header, config, times, table = {}, {}, {}, array("d")
    section = None
    x = y = z = e_abs = feed = fan = purge = 0.0
    temp = math.nan
    absolute, relative_e = True, False
    started = ended = False
    role, width, height, top = OTHER, 0.42, 0.2, 0.0
    for line in lines:
        line = line.lstrip()
        head = line[:1]
        if head == ";":
            if section == "header":
                if line.startswith("; HEADER_BLOCK_END"):
                    section = None
                else:
                    key, _, value = line[1:].partition(":")
                    header[key.strip()] = value.strip()
            elif section == "config":
                if line.startswith("; CONFIG_BLOCK_END"):
                    section = None
                else:
                    key, _, value = line[1:].partition("=")
                    config[key.strip()] = value.strip()
            elif line.startswith("; FEATURE: "):
                name = line[11:].strip()
                role = _ROLES[name] if name in _ROLES else _guess_role(name)
            elif line.startswith("; LINE_WIDTH: "):
                width = float(line[14:])
            elif line.startswith("; LAYER_HEIGHT: "):
                height = float(line[16:])
            elif line.startswith("; Z_HEIGHT: "):
                top = round(float(line[12:]), 4)
            elif line.startswith("; CHANGE_LAYER"):
                started = True
            elif line.startswith("; MACHINE_END_GCODE_START"):
                ended = True
            elif line.startswith("; HEADER_BLOCK_START"):
                section = "header"
            elif line.startswith("; CONFIG_BLOCK_START"):
                section = "config"
            continue
        if head not in ("G", "M"):
            continue
        words = line.split(";", 1)[0].split()
        if not words:
            continue
        command = words[0]
        args = {}
        for word in words[1:]:
            try:
                args[word[0]] = float(word[1:])
            except ValueError:
                pass
        inside = started and not ended
        if command in ("G0", "G1", "G2", "G3"):
            nx, ny, nz = ((args[k] if absolute else old + args[k]) if k in args else old
                          for k, old in (("X", x), ("Y", y), ("Z", z)))
            e = args.get("E")
            de = 0.0
            if e is not None:
                de = e if relative_e else e - e_abs
                if not relative_e:
                    e_abs = e
            feed = args.get("F", feed)
            points = [(nx, ny)]
            if command in ("G2", "G3"):
                i, j = args.get("I", 0.0), args.get("J", 0.0)
                cx, cy, radius = x + i, y + j, math.hypot(i, j)
                a0, a1 = math.atan2(y - cy, x - cx), math.atan2(ny - cy, nx - cx)
                sweep = (a1 - a0) % math.tau if command == "G3" else -((a0 - a1) % math.tau)
                if nx == x and ny == y:
                    sweep = math.tau if command == "G3" else -math.tau
                n = max(1, math.ceil(abs(sweep) * radius / 0.5), math.ceil(abs(sweep) / (math.pi / 12)))
                points = [(cx + radius * math.cos(a0 + sweep * k / n), cy + radius * math.sin(a0 + sweep * k / n))
                          for k in range(1, n)] + points
                length = math.hypot(radius * sweep, nz - z)
            else:
                length = math.dist((x, y, z), (nx, ny, nz))
            if inside and feed > 0:
                times[top] = times.get(top, 0.0) + (length or abs(de)) / feed * 60
            if de > 0 and (len(points) > 1 or nx != x or ny != y):
                if inside:
                    px, py = x, y
                    for qx, qy in points:
                        table.extend((px, py, qx, qy, top, height, width, role, de / len(points), fan, temp))
                        px, py = qx, qy
                elif not started:
                    purge += de
            x, y, z = nx, ny, nz
        elif command == "M106" and args.get("P", 1) == 1:
            fan = args.get("S", 255.0) / 2.55
        elif command == "M107" and args.get("P", 1) == 1:
            fan = 0.0
        elif command in ("M104", "M109"):
            value = args.get("S", args.get("R", 0.0))
            if value > 0:
                temp = value
        elif command == "M82":
            relative_e, e_abs = False, 0.0
        elif command == "M83":
            relative_e = True
        elif command == "G90":
            absolute = True
        elif command == "G91":
            absolute = False
        elif command == "G92":
            x, y, z = args.get("X", x), args.get("Y", y), args.get("Z", z)
            e_abs = args.get("E", e_abs)
        elif command == "G4" and inside:
            times[top] = times.get(top, 0.0) + args.get("S", args.get("P", 0.0) / 1000)
    data = np.frombuffer(table, dtype=float).reshape(-1, len(_COLUMNS))
    return header, config, {name: data[:, i] for i, name in enumerate(_COLUMNS)}, times, purge


def _occupancy(triangles, vm):
    """Share of each analysis cell that lies inside the mesh."""
    shape = np.array(vm.mask.shape)
    s = next((s for s in (3, 2) if shape.prod() * s**3 <= 8_000_000), 1)
    fine = voxelize_mesh(triangles, np.eye(3), vm.h / s, grid=(vm.origin, shape * s),
                         layer_mm=vm.spacing[2] / s).mask
    return fine.reshape(shape[0], s, shape[1], s, shape[2], s).mean(axis=(1, 3, 5))


class GcodePrint:
    """A sliced plate. Call align() to express every output in the part's build frame."""

    def __init__(self, header, config, seg, times, purge_mm):
        self.header, self.config = header, config
        self.offset = np.zeros(3)
        self._mesh = None
        role = seg["role"].astype(np.int8)
        part = np.isin(role, _PART)
        if not part.any():
            raise ValueError("No printed layers found. Expected G-code sliced by Bambu Studio.")
        self._tops = np.unique(seg["z"][part])
        count = len(self._tops)
        # Support-only Z levels belong to the next part layer: they lengthen the wait before it is welded.
        level = np.minimum(np.searchsorted(self._tops, seg["z"] - 1e-6), count - 1)
        order = np.argsort(level, kind="stable")
        self._seg = {name: values[order] for name, values in seg.items()}
        self._seg["role"], self._seg["layer"] = role[order], level[order]
        role, level, part = role[order], level[order], part[order]

        s = self._seg
        length = np.hypot(s["x1"] - s["x0"], s["y1"] - s["y0"])
        weight = length * part
        total = np.bincount(level, weights=weight, minlength=count)

        def per_layer(values):
            return np.bincount(level, weights=weight * values, minlength=count) / np.maximum(total, 1e-12)

        self.fan_pct = per_layer(s["fan"])
        default_c = _number(config.get("nozzle_temperature"), math.nan)
        self.nozzle_c = per_layer(np.where(np.isfinite(s["temp"]), s["temp"], default_c))
        # From the layer tops: bridges report the nozzle diameter as their LAYER_HEIGHT.
        self.layer_height = np.round(np.diff(self._tops, prepend=0.0), 4)
        self.layer_height[0] = np.median(s["h"][part & (level == 0)])

        raw = np.zeros(count)
        for z, seconds in times.items():
            raw[min(np.searchsorted(self._tops, z - 1e-6), count - 1)] += seconds
        model = _duration(next((v for k, v in header.items() if k.startswith("model printing time")), ""))
        # Feed rates ignore acceleration, so the slicer's own total fixes the scale.
        self.layer_time_s = raw * (model / raw.sum() if model and raw.sum() else 1.0)
        self.print_time_s = float(self.layer_time_s.sum())

        area = math.pi * (_number(config.get("filament_diameter"), 1.75) / 2) ** 2
        grams = area * _number(config.get("filament_density"), 1.24) / 1000
        volume = s["e"] * area
        self.mass_g = float(s["e"][part].sum() * grams)
        self.support_g = float(s["e"][role == SUPPORT].sum() * grams)
        self.other_g = float(s["e"][role == OTHER].sum() * grams)
        self.purge_g = float(purge_mm * grams)
        self._volume = volume

    @property
    def _floor(self):
        """Plate Z under the first part layer (above a raft, if any)."""
        return self._tops[0] - self.layer_height[0]

    @property
    def layer_top(self):
        return self._tops + self.offset[2]

    def settings(self) -> PrintSettings:
        return PrintSettings.from_bambu({k: v.split(",")[0] for k, v in self.config.items()})

    def _plate_bounds(self):
        s = self._seg
        keep = np.isin(s["role"], _PART)
        r = s["width"][keep] / 2
        x0, x1, y0, y1 = (s[k][keep] for k in ("x0", "x1", "y0", "y1"))
        return (np.array([(np.minimum(x0, x1) - r).min(), (np.minimum(y0, y1) - r).min()]),
                np.array([(np.maximum(x0, x1) + r).max(), (np.maximum(y0, y1) + r).max()]))

    def bounds(self) -> np.ndarray:
        """[[low], [high]] of the printed part, supports and brim excluded."""
        low, high = self._plate_bounds()
        return np.array([[*low, self._floor], [*high, self._tops[-1]]]) + self.offset

    def align(self, triangles):
        """Translate plate coordinates onto the part: centres match in XY, first layer on its lowest point."""
        mesh = np.asarray(triangles, float).reshape(-1, 3, 3)
        points = mesh.reshape(-1, 3)
        low, high = points.min(0), points.max(0)
        plate_low, plate_high = self._plate_bounds()
        shift = (low[:2] + high[:2]) / 2 - (plate_low + plate_high) / 2
        self.offset = np.array([shift[0], shift[1], low[2] - self._floor])
        self._mesh = mesh
        return self

    def sliced_model(self, vm, settings, material, misfit=0.05) -> SlicedModel:
        """Wall, solid and sparse shares of every cell of vm, measured from the extruded roads.

        misfit: share of the road volume that may lie clear of the cells before the print is refused."""
        if self._mesh is None:
            raise ValueError("Call align(triangles) before sliced_model")
        mask, spacing = vm.mask, np.asarray(vm.spacing, float)
        shape, size = np.array(mask.shape), int(mask.size)
        idx = np.argwhere(mask)
        flat = np.ravel_multi_index(idx.T, mask.shape)
        # Material of a cell outside the mask (its centre is off the part) goes to the nearest cell inside.
        distance, near = ndimage.distance_transform_edt(~mask, sampling=spacing, return_indices=True)
        target = np.ravel_multi_index(near, mask.shape).ravel()
        distance = distance.ravel()
        envelope = np.bincount(target, weights=_occupancy(self._mesh, vm).ravel() * spacing.prod(),
                               minlength=size)[flat]

        s = self._seg
        selected = np.flatnonzero(np.isin(s["role"], _PART))
        total = {name: np.zeros(size) for name in ("wall", "shell", "sparse", "c2", "s2")}
        stray = 0.0
        step = min(spacing[0] / 3, 0.4)
        limit = max(1.5 * spacing.max(), 1.0)
        slabs = max(1, int(math.ceil(self.layer_height.max() / spacing[2] - 1e-6)))
        for first in range(0, len(selected), 50_000):
            chunk = selected[first:first + 50_000]
            x0, y0 = s["x0"][chunk] + self.offset[0], s["y0"][chunk] + self.offset[1]
            dx, dy = s["x1"][chunk] - s["x0"][chunk], s["y1"][chunk] - s["y0"][chunk]
            length = np.hypot(dx, dy)
            count = np.maximum(np.ceil(length / step), 1).astype(np.int64)
            rep = np.repeat(np.arange(len(chunk)), count)
            t = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[rep]
            inverse = 1 / np.maximum(length, 1e-12)
            nx, ny = (-dy * inverse)[rep], (dx * inverse)[rep]
            road = chunk[rep]
            role = s["role"][road]
            angle = np.arctan2(dy, dx)[rep]
            thick = self.layer_height[s["layer"][road]]
            height = thick / slabs
            bottom = self._tops[s["layer"][road]] - thick + self.offset[2]
            share = self._volume[road] / count[rep] / 3
            # Three tracks across the width, each slab split between the two Z cells it overlaps.
            for across in (-1 / 3, 0.0, 1 / 3):
                off = across * s["width"][road]
                i = np.floor((x0[rep] + dx[rep] * t + off * nx - vm.origin[0]) / spacing[0]).astype(np.int64)
                j = np.floor((y0[rep] + dy[rep] * t + off * ny - vm.origin[1]) / spacing[1]).astype(np.int64)
                i, j = np.clip(i, 0, shape[0] - 1), np.clip(j, 0, shape[1] - 1)
                for slab in range(slabs):
                    a = (bottom + slab * height - vm.origin[2]) / spacing[2]
                    k = np.floor(a + 1e-9).astype(np.int64)
                    lower = np.clip((k + 1 - a) * spacing[2] / height, 0, 1)
                    for cell_k, fraction in ((k, lower), (k + 1, 1 - lower)):
                        cell = (i * shape[1] + j) * shape[2] + np.clip(cell_k, 0, shape[2] - 1)
                        value = share * fraction
                        stray += value[distance[cell] > limit].sum()
                        cell = target[cell]
                        wall = (role == OUTER) | (role == INNER)
                        for name, keep, weight in (
                                ("wall", wall, value), ("shell", (role == SOLID) | (role == BRIDGE), value),
                                ("sparse", role == SPARSE, value), ("c2", wall, value * np.cos(2 * angle)),
                                ("s2", wall, value * np.sin(2 * angle))):
                            total[name] += np.bincount(cell[keep], weights=weight[keep], minlength=size)
        if stray > misfit * self._volume[selected].sum():
            raise ValueError("The G-code does not match this part and orientation.")

        walls, shells, sparse = (total[name][flat] for name in ("wall", "shell", "sparse"))
        flow = (_number(self.config.get("filament_flow_ratio"), 1.0)
                * _number(self.config.get("print_flow_ratio"), 1.0))
        room = np.maximum(flow * envelope, 1e-12)
        f_wall = np.clip(walls / room, 0, 1)
        f_shell = np.minimum(np.clip(shells / room, 0, 1), 1 - f_wall)
        f_inf = 1 - f_wall - f_shell

        # A cell smaller than the infill pitch holds a whole line or none: average over one pitch.
        nominal = settings.sparse_infill_density
        line = _number(self.config.get("sparse_infill_line_width"), 0.0) or settings.inner_wall_line_width
        sigma = line / max(nominal, 0.05) / spacing

        def smooth(values):
            grid = np.zeros(mask.shape)
            grid[mask] = values
            return ndimage.gaussian_filter(grid, sigma, truncate=2.0)[mask]

        rho = np.where(f_inf > 0.05, smooth(sparse) / np.maximum(smooth(f_inf * room), 1e-12), nominal)
        angle = 0.5 * np.arctan2(total["s2"][flat], total["c2"][flat])
        tdir = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(idx))))
        tdir[walls <= 0] = [1.0, 0.0, 0.0]
        eroded = ndimage.binary_erosion(np.pad(mask, 1), ndimage.generate_binary_structure(3, 1))[1:-1, 1:-1, 1:-1]
        support_mm3 = float(self._volume[s["role"] == SUPPORT].sum())
        return SlicedModel(vm, idx, f_wall, f_shell, f_inf, tdir, ~eroded[mask], self.mass_g,
                           support_area_mm2(mask, vm.h, spacing[2]), settings, rho_inf=np.clip(rho, 0, 1),
                           source="gcode", support_mm3=support_mm3,
                           height_mm=build_height_mm(mask, spacing[2]))

    def toolpaths(self, max_segments=600_000) -> dict:
        """Roads for the viewer, layer by layer. Runs are merged within a heading window that widens as needed."""
        keep = self._seg["role"] < OTHER
        x0, y0, x1, y1, width, role, layer = (self._seg[k][keep] for k in
                                              ("x0", "y0", "x1", "y1", "width", "role", "layer"))
        n = len(x0)
        width = np.clip(np.rint(width * 100), 1, 255).astype(np.uint8)
        start = np.ones(n, bool)
        start[1:] = ((layer[1:] != layer[:-1]) | (role[1:] != role[:-1]) | (width[1:] != width[:-1])
                     | (np.abs(x0[1:] - x1[:-1]) > 1e-3) | (np.abs(y0[1:] - y1[:-1]) > 1e-3))
        heading = np.arctan2(y1 - y0, x1 - x0)
        # Specks have no meaningful direction: they inherit the previous one.
        solid = start | (np.hypot(x1 - x0, y1 - y0) > 0.02)
        heading = heading[np.maximum.accumulate(np.where(solid, np.arange(n), 0))]
        turn = np.zeros(n)
        turn[1:] = (np.diff(heading) + np.pi) % (2 * np.pi) - np.pi
        turn[start] = 0
        total = np.cumsum(turn)
        total -= total[np.maximum.accumulate(np.where(start, np.arange(n), 0))]
        # shortcut: zigzag corners never merge, so a very large part can stay above max_segments;
        # add level-of-detail on the sparse infill if the viewer chokes on one.
        for degrees in (0.5, 4, 8, 15, 30):
            key = np.rint(total / math.radians(degrees))
            cut = start.copy()
            cut[1:] |= key[1:] != key[:-1]
            if cut.sum() <= max_segments:
                break
        first = np.flatnonzero(cut)
        last = np.append(first[1:], n) - 1
        xy = np.column_stack((x0[first], y0[first], x1[last], y1[last])) + np.tile(self.offset[:2], 2)
        begin = np.searchsorted(layer[first], np.arange(len(self._tops) + 1))
        layers = [dict(z=round(float(z), 4), h=round(float(h), 4), time_s=round(float(t), 2),
                       fan=round(float(f), 1), start=int(a), count=int(b - a))
                  for z, h, t, f, a, b in zip(self.layer_top, self.layer_height, self.layer_time_s,
                                              self.fan_pct, begin, begin[1:])]

        def pack(values):
            return base64.b64encode(values.tobytes()).decode("ascii")

        return dict(features=list(VIEW_FEATURES), layers=layers, count=len(first), xy=pack(xy.astype("<f4")),
                    width=pack(width[first]), feature=pack(role[first].astype(np.uint8)))


def load_print(path) -> GcodePrint:
    with _open(path) as lines:
        return GcodePrint(*_parse(lines))
