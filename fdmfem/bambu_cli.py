"""Slice a closed part headless with the locally installed Bambu Studio."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np

from .profiles import Catalog, _read

TIMEOUT_S = 600
# Bed type -> filament key holding its temperature. Zero means the filament cannot use that plate.
_BEDS = {"Textured PEI Plate": "textured_plate_temp", "High Temp Plate": "hot_plate_temp",
         "Engineering Plate": "eng_plate_temp", "Supertack Plate": "supertack_plate_temp",
         "Cool Plate": "cool_plate_temp"}
_ID = {"machine": "printer_settings_id", "process": "print_settings_id", "filament": "filament_settings_id"}


def _executable():
    found = shutil.which("bambu-studio")
    if found:
        return found
    for path in (Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Bambu Studio/bambu-studio.exe",
                 Path("/Applications/BambuStudio.app/Contents/MacOS/BambuStudio")):
        if path.is_file():
            return str(path)
    return None


def available() -> bool:
    return _executable() is not None


@lru_cache(maxsize=1)
def _catalog():
    return Catalog()


def _first(value):
    return (value[0] if value else "") if isinstance(value, list) else value


def _text(value):
    return str(int(value)) if isinstance(value, bool) else str(value)


def _preset_files(config, overrides):
    """Split a merged Catalog.settings config back into the three preset files Studio loads."""
    catalog = _catalog()
    values, keys, names = dict(config), {}, {}
    for kind in ("machine", "process", "filament"):
        names[kind] = str(_first(config.get(_ID[kind])))
        presets = catalog._presets(kind)
        if names[kind] not in presets:
            raise ValueError(f"Unknown {kind} preset: {names[kind]!r}")
        preset = presets[names[kind]]
        paths = {item["name"]: item["sub_path"] for item in catalog._data[f"{kind}_list"]}
        own = _read(catalog._root / paths[names[kind]])
        keys[kind] = set().union(*presets.values())
        # Catalog.settings drops "include", which holds the printer's real start and layer G-code.
        for name in preset.get("include") or ():
            template = _read(catalog._root / paths[name])
            keys[kind] |= set(template)
            values.update({k: v for k, v in template.items()
                           if k not in own and values.get(k) == preset.get(k)})
    for key, value in overrides.items():
        current = values.get(key)
        if isinstance(value, (list, tuple)):
            values[key] = [_text(v) for v in value]
        elif isinstance(current, list):
            values[key] = [_text(value)] * max(len(current), 1)
        else:
            values[key] = _text(value)

    files = {kind: {} for kind in names}
    for key, value in values.items():
        kind = next((k for k in ("filament", "machine", "process") if key in keys[k]), "process")
        files[kind][key] = value
    for kind, data in files.items():
        for key in (*_ID.values(), "inherits", "include", "instantiation", "setting_id"):
            data.pop(key, None)
        data.update({_ID[kind]: config[_ID[kind]], "type": kind, "name": names[kind], "from": "system"})
        if kind != "machine":
            data["compatible_printers"] = [names["machine"]]
    return values, {kind: json.dumps(data, sort_keys=True) for kind, data in files.items()}


def _stl(triangles, values):
    """Binary STL with the part centred on the plate and resting on it. Never rotated."""
    t = np.asarray(triangles, float)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(t).all():
        raise ValueError("Triangles must be a finite (n, 3, 3) array")
    area = np.array([[float(c) for c in point.split("x")] for point in values["printable_area"]])
    low, high = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    shift = (area.min(0) + area.max(0)) / 2 - (low[:2] + high[:2]) / 2
    records = np.zeros(len(t), dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    records["vertices"] = t + [shift[0], shift[1], -low[2]]
    return bytes(80) + struct.pack("<I", len(t)) + records.tobytes()


def slice_part(triangles, config, workdir, overrides=None) -> Path:
    """Return the .gcode.3mf for build-frame triangles. Results are cached in workdir by content."""
    executable = _executable()
    if executable is None:
        raise ValueError("Bambu Studio was not found on PATH or in its default install folder.")
    overrides = dict(overrides or {})
    bed = overrides.pop("curr_bed_type", None)
    values, files = _preset_files(config, overrides)
    if bed is None:
        bed = next((name for name in (values.get("curr_bed_type"), *_BEDS)
                    if name in _BEDS and float(_first(values.get(_BEDS[name])) or 0) > 0), None)
        if bed is None:
            raise ValueError("The filament has no bed temperature for any build plate.")
    mesh = _stl(triangles, values)
    digest = hashlib.sha256(f"{executable}:{os.path.getmtime(executable)}:{bed}".encode())
    for part in (mesh, *(files[kind].encode() for kind in sorted(files))):
        digest.update(hashlib.sha256(part).digest())
    run = Path(workdir).resolve() / digest.hexdigest()[:20]
    result = run / "part.gcode.3mf"
    if result.is_file():
        return result

    run.mkdir(parents=True, exist_ok=True)
    (run / "part.stl").write_bytes(mesh)
    for kind, text in files.items():
        (run / f"{kind}.json").write_text(text, encoding="utf-8")
    report, output = run / "result.json", run / "out.gcode.3mf"
    for stale in (report, output):
        stale.unlink(missing_ok=True)
    # Relative preset names: --load-settings splits on ";", which a folder name may contain.
    command = [executable, "--load-settings", "machine.json;process.json", "--load-filaments", "filament.json",
               "--curr-bed-type", bed, "--arrange", "0", "--orient", "0", "--slice", "0",
               "--export-3mf", output.name, "--outputdir", str(run), "part.stl"]
    try:
        subprocess.run(command, cwd=run, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=TIMEOUT_S,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"Bambu Studio did not finish within {TIMEOUT_S} s.") from exc
    # The exit code is unreliable; result.json carries the verdict.
    try:
        verdict = json.loads(report.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError("Bambu Studio stopped without writing result.json.") from exc
    if verdict.get("return_code") != 0 or not output.is_file():
        raise ValueError(f"Bambu Studio: {verdict.get('error_string') or 'slicing failed'}")
    output.replace(result)
    return result
