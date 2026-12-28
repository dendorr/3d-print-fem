"""Approximate printed wall, skin and infill fractions on a voxel grid."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .geometry import VoxelModel


@dataclass
class PrintSettings:
    wall_loops: int
    sparse_infill_density: float
    sparse_infill_pattern: str
    top_shell_layers: int
    bottom_shell_layers: int
    layer_height: float
    outer_wall_line_width: float
    inner_wall_line_width: float
    nozzle_temperature: float
    fan_speed: float
    infill_direction: float
    top_shell_thickness: float = 0.0
    bottom_shell_thickness: float = 0.0
    build_direction: tuple = (0., 0., 1.)
    fan_max_speed: float | None = None  # used on short layers

    def __post_init__(self):
        counts = self.wall_loops, self.top_shell_layers, self.bottom_shell_layers
        if any(not isinstance(n, int) or n < 0 for n in counts):
            raise ValueError("Wall and shell counts must be nonnegative integers")
        if not 0 <= self.sparse_infill_density <= 1 or not self.sparse_infill_pattern:
            raise ValueError("Provide an infill pattern and a density between 0 and 1")
        for value in (self.layer_height, self.inner_wall_line_width, self.outer_wall_line_width,
                      self.nozzle_temperature):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Layer height, line widths and nozzle temperature must be positive")
        fans = [f for f in (self.fan_speed, self.fan_max_speed) if f is not None]
        if any(not 0 <= f <= 100 for f in fans) or not math.isfinite(self.infill_direction):
            raise ValueError("Invalid fan speed or infill direction")
        if any(not math.isfinite(t) or t < 0 for t in (self.top_shell_thickness, self.bottom_shell_thickness)):
            raise ValueError("Shell thickness must be finite and nonnegative")

    @classmethod
    def from_bambu(cls, config: dict) -> "PrintSettings":
        """Parse a resolved single-filament preset using the standard flow mode."""
        def value(key):
            raw = config.get(key)
            if isinstance(raw, (tuple, list)):
                raw = raw[0] if raw else None
            if raw is None or not str(raw).strip():
                raise ValueError(f"Missing profile setting: {key}")
            return str(raw).strip()

        def number(key):
            return float(value(key).removesuffix("%"))

        def width(key):
            if key not in config or number(key) == 0:
                key = "line_width"
            if value(key).endswith("%"):
                return number(key) * number("nozzle_diameter") / 100
            return number(key)

        return cls(
            wall_loops=int(value("wall_loops")),
            sparse_infill_density=number("sparse_infill_density") / 100,
            sparse_infill_pattern=value("sparse_infill_pattern").lower(),
            top_shell_layers=int(value("top_shell_layers")),
            bottom_shell_layers=int(value("bottom_shell_layers")),
            layer_height=number("layer_height"),
            outer_wall_line_width=width("outer_wall_line_width"),
            inner_wall_line_width=width("inner_wall_line_width"),
            nozzle_temperature=number("nozzle_temperature"),
            # Minimum, not the min/max mean: long layers run at fan_min, and large parts are all long layers.
            fan_speed=number("fan_min_speed"),
            fan_max_speed=max(number("fan_min_speed"), number("fan_max_speed")),
            infill_direction=number("infill_direction"),
            top_shell_thickness=float(config.get("top_shell_thickness", 0)),
            bottom_shell_thickness=float(config.get("bottom_shell_thickness", 0)),
        )

    def wall_thickness(self) -> float:
        if not self.wall_loops:
            return 0.
        overlap = self.layer_height * (1 - math.pi / 4)
        return self.outer_wall_line_width + (self.wall_loops - 1) * self.inner_wall_line_width - self.wall_loops * overlap


@dataclass
class SlicedModel:
    vm: VoxelModel
    idx: np.ndarray
    f_wall: np.ndarray
    f_shell: np.ndarray
    f_inf: np.ndarray
    tdir: np.ndarray
    surface: np.ndarray
    mass_g: float
    support_mm2: float
    settings: PrintSettings
    rho_inf: np.ndarray | None = None
    source: str = "synthetic"
    support_mm3: float = 0.0
    height_mm: float = 0.0
    bond: np.ndarray | None = None          # interlayer strength factor, None = 1
    residual_mpa: np.ndarray | None = None  # interlayer residual tension, None = 0


def _overhangs(m: np.ndarray, h: float, dz: float) -> np.ndarray:
    """Find unsupported voxels above the first occupied layer at a 45 degree threshold."""
    reach = min(max(m.shape[:2]), int(dz / h))
    below_dil = ndimage.maximum_filter(m, size=(2 * reach + 1, 2 * reach + 1, 1))
    below_empty = np.zeros(m.shape, dtype=bool)
    below_empty[:, :, 1:] = m[:, :, 1:] & ~below_dil[:, :, :-1]
    zmin = np.argmax(m.any(axis=(0, 1)))
    below_empty[:, :, : zmin + 1] = False
    return below_empty


def support_area_mm2(m: np.ndarray, h: float, dz: float | None = None) -> float:
    return float(_overhangs(m, h, h if dz is None else dz).sum() * h * h)


def support_volume_mm3(m: np.ndarray, h: float, dz: float | None = None) -> float:
    """Measure empty columns under overhangs down to the build plate or part."""
    ov = _overhangs(m, h, h if dz is None else dz)
    zmin = int(np.argmax(m.any(axis=(0, 1))))
    col = np.zeros(m.shape[:2], bool)
    n = 0
    for k in range(m.shape[2] - 2, zmin - 1, -1):
        col = (col | ov[:, :, k + 1]) & ~m[:, :, k]
        n += int(col.sum())
    return float(n * h ** 2 * (h if dz is None else dz))


def build_height_mm(m: np.ndarray, h: float) -> float:
    zs = np.nonzero(m.any(axis=(0, 1)))[0]
    return float((zs[-1] - zs[0] + 1) * h) if len(zs) else 0.0


def slice_model(vm: VoxelModel, s: PrintSettings, mat) -> SlicedModel:
    m = vm.mask
    h = vm.h
    dz = vm.spacing[2]
    nz = m.shape[2]
    pad = np.pad(m, 1, constant_values=False)

    d2 = np.zeros(m.shape)
    tx = np.zeros(m.shape)
    ty = np.zeros(m.shape)
    for k in range(nz):
        sl = pad[:, :, k + 1]
        if not sl.any():
            continue
        d = ndimage.distance_transform_edt(sl, sampling=h)
        ds = ndimage.gaussian_filter(d, 1.0)
        gx, gy = np.gradient(ds)
        nrm = np.hypot(gx, gy) + 1e-12
        d2[:, :, k] = d[1:-1, 1:-1]
        tx[:, :, k] = (-gy / nrm)[1:-1, 1:-1]
        ty[:, :, k] = (gx / nrm)[1:-1, 1:-1]

    up = np.zeros(m.shape, dtype=np.int32)
    dn = np.zeros(m.shape, dtype=np.int32)
    up[:, :, -1] = m[:, :, -1]
    for k in range(nz - 2, -1, -1):
        up[:, :, k] = np.where(m[:, :, k], up[:, :, k + 1] + 1, 0)
    dn[:, :, 0] = m[:, :, 0]
    for k in range(1, nz):
        dn[:, :, k] = np.where(m[:, :, k], dn[:, :, k - 1] + 1, 0)

    idx = np.argwhere(m)
    I, J, K = idx[:, 0], idx[:, 1], idx[:, 2]

    f_wall = np.clip((s.wall_thickness() - d2[I, J, K] + h) / h, 0., 1.)
    t_top = max(s.top_shell_layers * s.layer_height, s.top_shell_thickness)
    t_bot = max(s.bottom_shell_layers * s.layer_height, s.bottom_shell_thickness)
    f_top = np.clip((t_top - (up[I, J, K] - 1) * dz) / dz, 0, 1) if t_top > 0 else 0 * f_wall
    f_bot = np.clip((t_bot - (dn[I, J, K] - 1) * dz) / dz, 0, 1) if t_bot > 0 else 0 * f_wall
    f_shell = (1 - f_wall) * np.maximum(f_top, f_bot)
    f_inf = 1.0 - f_wall - f_shell

    tdir = np.stack([tx[I, J, K], ty[I, J, K], np.zeros(len(idx))], -1)
    bad = np.linalg.norm(tdir, axis=1) < 0.5
    tdir[bad] = [1.0, 0.0, 0.0]

    er = ndimage.binary_erosion(pad, structure=ndimage.generate_binary_structure(3, 1))[1:-1, 1:-1, 1:-1]
    surface = ~er[I, J, K]

    vol = h * h * dz / 1000.0
    solid = (f_wall + f_shell) * getattr(mat, "fill_solid", 1.)
    mass = mat.density * vol * float(np.sum(solid + f_inf * s.sparse_infill_density))
    support = support_area_mm2(m, h, dz)

    return SlicedModel(vm, idx, f_wall, f_shell, f_inf, tdir, surface, mass, support, s,
                       support_mm3=support_volume_mm3(m, h, dz), height_mm=build_height_mm(m, dz))
