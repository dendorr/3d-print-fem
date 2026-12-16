"""Read Bambu Studio's installed system profiles without loading G-code templates."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path


def _manifest(path):
    if path is not None:
        path = Path(path).expanduser()
        return path / "BBL.json" if path.is_dir() else path
    home = Path.home()
    roots = [
        Path(os.getenv("APPDATA", home / "AppData/Roaming")) / "BambuStudio/system",
        Path(os.getenv("XDG_CONFIG_HOME", home / ".config")) / "BambuStudio/system",
        home / "Library/Application Support/BambuStudio/system",
        Path(os.getenv("ProgramFiles", "C:/Program Files")) / "Bambu Studio/resources/profiles",
        Path("/Applications/BambuStudio.app/Contents/Resources/profiles"),
        Path("/usr/share/BambuStudio/resources/profiles"),
    ]
    for root in roots:
        if (root / "BBL.json").is_file():
            return root / "BBL.json"
    raise FileNotFoundError("Install Bambu Studio or specify the folder containing BBL.json.")


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def _rectangle(points):
    if isinstance(points, str):
        points = points.split(",")
    xy = {tuple(map(float, p.split("x"))) for p in points}
    xs, ys = zip(*xy, strict=True)
    left, right = min(xs), max(xs)
    bottom, top = min(ys), max(ys)
    if (len(xy) != 4 or xy != {(x, y) for x in (left, right) for y in (bottom, top)}
            or not all(map(math.isfinite, (*xs, *ys)))):
        raise ValueError("Expected a rectangular print area")
    return left, bottom, right, top


class Catalog:
    """Resolve named presets from one version of the BBL manifest."""

    def __init__(self, path=None):
        index = _manifest(path)
        self._data = _read(index)
        self.version = self._data["version"]
        self._root = (index.parent / index.stem).resolve()
        self._loaded = {}

    def _presets(self, kind):
        if kind in self._loaded:
            return self._loaded[kind]
        raw = {}
        for item in self._data[f"{kind}_list"]:
            name = item["name"]
            path = (self._root / item["sub_path"]).resolve()
            if not path.is_relative_to(self._root) or path.suffix != ".json":
                raise ValueError(f"Invalid preset path for {name}")
            profile = _read(path)
            if name in raw or profile.get("name") != name:
                raise ValueError(f"Duplicate or mismatched {kind} preset: {name}")
            raw[name] = profile

        resolved = {}

        def resolve(name, stack=()):
            if name not in raw or name in stack:
                raise ValueError(f"Broken {kind} inheritance: {' -> '.join((*stack, name))}")
            if name not in resolved:
                parent = raw[name].get("inherits")
                base = resolve(parent, (*stack, name)) if parent else {}
                resolved[name] = base | raw[name]
            return resolved[name]

        self._loaded[kind] = {
            n: resolve(n) for n, p in raw.items()
            if p.get("instantiation") in ("true", True) and p.get("type") == kind
        }
        return self._loaded[kind]

    def printers(self):
        return sorted(self._presets("machine"))

    def _machine(self, printer):
        machine = self._presets("machine").get(printer)
        if machine is None:
            raise ValueError(f"Unknown printer preset: {printer}")
        return machine

    def _compatible(self, kind, printer):
        self._machine(printer)
        matches = []
        for name, profile in self._presets(kind).items():
            printers = profile.get("compatible_printers")
            if not isinstance(printers, list) or printer not in printers:
                continue
            # Only explicit compatibility lists can be evaluated without Studio's expression engine.
            if not any(profile.get(key) for key in ("compatible_printers_condition",
                                                    "compatible_prints_condition", "compatible_prints")):
                matches.append(name)
        return sorted(matches)

    def filaments(self, printer):
        return self._compatible("filament", printer)

    def processes(self, printer):
        return self._compatible("process", printer)

    def settings(self, printer, filament, process):
        """Return independent Bambu settings, keeping native array-valued fields."""
        cfg = self._machine(printer)
        for kind, selection in (("process", process), ("filament", filament)):
            if selection not in self._compatible(kind, printer):
                raise ValueError(f"Unsupported {kind} preset for {printer}: {selection}")
            cfg = cfg | self._presets(kind)[selection]
        for key in ("type", "name", "inherits", "from", "instantiation", "description",
                    "setting_id", "include", "compatible_printers"):
            cfg.pop(key, None)
        cfg.update(printer_settings_id=printer, filament_settings_id=filament,
                   print_settings_id=process)
        return deepcopy(cfg)

    def volume(self, printer):
        """Conservative printable dimensions in mm, common to every nozzle."""
        machine = self._machine(printer)
        left, bottom, right, top = _rectangle(machine["printable_area"])
        for area in machine.get("extruder_printable_area", []):
            x0, y0, x1, y1 = _rectangle(area)
            left, bottom = max(left, x0), max(bottom, y0)
            right, top = min(right, x1), min(top, y1)
        width, depth = right - left, top - bottom
        excluded = machine.get("bed_exclude_area")
        if excluded:
            x0, y0, x1, y1 = _rectangle(excluded)
            if x1 > left and x0 < right and y1 > bottom and y0 < top:
                width, depth = max(
                    ((max(x0 - left, right - x1), depth), (width, max(y0 - bottom, top - y1))),
                    key=math.prod,
                )
        height = float(machine["printable_height"])
        if not math.isfinite(height) or min(width, depth, height) <= 0:
            raise ValueError(f"Invalid print volume for {printer}")
        return width, depth, height
