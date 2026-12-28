"""Bambu Studio process and filament presets holding only the settings that changed.

PrintSettings field names are the Studio CONFIG keys, except ``fan_speed`` (it is fan_min_speed, as
``PrintSettings.from_bambu`` reads it) and ``build_direction`` (a rotation of the part, not a preset key).
"""
from dataclasses import asdict, is_dataclass
import json


_FILAMENT = {"nozzle_temperature": "nozzle_temperature", "fan_speed": "fan_min_speed",
             "fan_max_speed": "fan_max_speed"}


def _fields(settings):
    return asdict(settings) if is_dataclass(settings) else dict(settings)


def _first(value):
    return value[0] if isinstance(value, (list, tuple)) else value


def changes(base, best, config):
    """What differs between two PrintSettings, as (process, filament) Studio keys and values.

    ``{**process, **filament}`` is also the override dictionary for slicing.
    """
    old, new = _fields(base), _fields(best)
    process, filament = {}, {}

    def like_config(key, text):  # filament options are lists with one entry per extruder variant
        return [text] * len(config[key]) if isinstance(config[key], (list, tuple)) else text

    for field, value in new.items():
        if field == "build_direction" or value == old.get(field):
            continue
        if field in _FILAMENT:
            filament[_FILAMENT[field]] = like_config(_FILAMENT[field], f"{value:g}")
        elif field == "sparse_infill_density":
            process[field] = f"{value * 100:g}%"
        else:
            process[field] = value if isinstance(value, str) else f"{value:g}"
    low = filament.get("fan_min_speed")
    if low and float(_first(low)) > float(_first(filament.get("fan_max_speed", config["fan_max_speed"]))):
        filament["fan_max_speed"] = low  # a minimum above the maximum is not a valid fan curve
    return process, filament


def _preset(id_key, config, values, name, version):
    parent = _first(config[id_key])
    name = name or f"{parent} - 3D Print FEM"
    return json.dumps({
        "from": "User", "inherits": parent, "is_custom_defined": "0", "name": name,
        id_key: [name] if id_key == "filament_settings_id" else name,
        "version": ".".join(str(int(part)) for part in version.split(".")),  # 02.08.00.06 -> 2.8.0.6
        **values,
    }, indent=4)


def process_json(config, process, name=None, version="2.0.0.0"):
    """Importable process preset text. ``config`` is Catalog.settings(...), ``version`` is Catalog.version."""
    return _preset("print_settings_id", config, process, name, version)


def filament_json(config, filament, name=None, version="2.0.0.0"):
    """Importable filament preset text: nozzle temperature and fan live here, not in the process."""
    return _preset("filament_settings_id", config, filament, name, version)
