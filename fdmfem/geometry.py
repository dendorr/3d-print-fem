"""CAD geometry in mm. Build coordinates are R @ x_cad, with +Z up."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

MESH_EXTENSIONS = (".stl", ".3mf", ".step", ".stp")


def read_stl(path: str) -> np.ndarray:
    """Read binary or ASCII STL in millimeters."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if n and 84 + n * 50 == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([
                ("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                count=n, offset=84)
            return rec["v"].astype(np.float64)
    txt = data.decode("utf-8", errors="ignore")
    nums = re.findall(r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", txt)
    v = np.array(nums, dtype=np.float64)
    if len(v) == 0 or len(v) % 3:
        raise ValueError(f"Invalid STL: {path}")
    return v.reshape(-1, 3, 3)


def _parse_transform(s: str | None) -> np.ndarray:
    """Convert a 3MF row-vector transform to a homogeneous column matrix."""
    M = np.eye(4)
    if not s:
        return M
    a = [float(x) for x in s.split()]
    m = np.array(a).reshape(4, 3)
    M[:3, :3] = m[:3, :3].T
    M[:3, 3] = m[3, :]
    return M


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


@dataclass
class ThreeMF:
    triangles_cad: np.ndarray
    build_rotation: np.ndarray
    object_name: str
    translation: np.ndarray


def read_3mf(path: str) -> ThreeMF:
    """Read one printable build item, including externally referenced components."""
    try:
        with zipfile.ZipFile(path) as archive:
            return _read_build(archive)
    except (zipfile.BadZipFile, ET.ParseError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Invalid 3MF file: {exc}") from exc


def _read_build(archive):
    units = {"micron": .001, "millimeter": 1, "centimeter": 10, "inch": 25.4,
             "foot": 304.8, "meter": 1000}
    names = {name.lower(): name for name in archive.namelist()}
    if sum(f.file_size for f in archive.infolist() if f.filename.lower().endswith(".model")) > 128 * 1024**2:
        raise ValueError("3MF geometry exceeds the uncompressed size limit of 128 MiB")
    models = {}

    def model(filename):
        if filename not in models:
            node = ET.fromstring(archive.read(names[filename]))
            models[filename] = node, {e.attrib["id"]: e for e in node.findall(".//{*}object")}
        return models[filename]

    root_path = "3d/3dmodel.model"
    root, objects = model(root_path)
    unit = root.get("unit", "millimeter")
    scale = units[unit]
    items = [i for i in root.findall("./{*}build/{*}item")
             if i.get("printable", "1") not in {"0", "false"}]
    if len(items) != 1:
        raise ValueError("Export exactly one printable part per 3MF file")

    def triangles(filename, oid, transform, ancestors):
        key = filename, oid
        if key in ancestors:
            raise ValueError("Cyclic 3MF component reference")
        doc, index = model(filename)
        if doc.get("unit", "millimeter") != unit:
            raise ValueError("Mixed 3MF units are unsupported")
        obj = index[oid]
        mesh = obj.find("{*}mesh")
        if mesh is not None:
            vertices = np.array([[float(v.attrib[k]) for k in ("x", "y", "z")]
                                 for v in mesh.findall("./{*}vertices/{*}vertex")])
            faces = np.array([[int(t.attrib[k]) for k in ("v1", "v2", "v3")]
                              for t in mesh.findall("./{*}triangles/{*}triangle")])
            if not len(faces) or faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError("Invalid 3MF face indices")
            return (vertices @ transform[:3, :3].T + transform[:3, 3])[faces]
        parts = []
        for child in obj.findall("./{*}components/{*}component"):
            sub = next((v.lstrip("/").lower() for k, v in child.attrib.items()
                        if _local(k) == "path"), filename)
            parts.append(triangles(sub, child.attrib["objectid"],
                                   transform @ _parse_transform(child.get("transform")),
                                   ancestors | {key}))
        if not parts:
            raise ValueError("3MF object has no mesh")
        return np.concatenate(parts)

    item = items[0]
    oid = item.attrib["objectid"]
    placed = _parse_transform(item.get("transform"))
    if not np.isfinite(placed).all():
        raise ValueError("Invalid 3MF build transform")
    # Keep scale in the geometry so units remain mm after reorientation.
    u, _, vt = np.linalg.svd(placed[:3, :3])
    rotation = u @ vt
    stretch = np.eye(4)
    stretch[:3, :3] = rotation.T @ placed[:3, :3]
    mesh = triangles(root_path, oid, stretch, set()) * scale
    name = objects[oid].get("name", f"Object {oid}")
    return ThreeMF(mesh, rotation, name, placed[:3, 3] * scale)


def read_step(path) -> np.ndarray:
    """Tessellate one closed STEP solid in millimeters using the local SolidCraft CLI."""
    installed = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "SolidCraft" / "solidcraft-cli.exe"
    cli = str(installed) if installed.is_file() else shutil.which("solidcraft-cli")
    if cli is None:
        raise ValueError("STEP import requires SolidCraft CLI. Install SolidCraft or add solidcraft-cli to PATH.")
    with TemporaryDirectory() as directory:
        mesh = Path(directory) / "part.stl"
        metadata = Path(directory) / "part.json"
        try:
            subprocess.run([cli, "run", "--in", str(Path(path).resolve()), "--out", str(mesh),
                            "--json-out", str(metadata), "--quiet"], check=True, timeout=60,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            bodies = json.loads(metadata.read_text(encoding="utf-8"))["bodies"]
            if len(bodies) != 1 or bodies[0]["closed"] is not True:
                raise ValueError("Export exactly one closed solid per STEP file.")
            return read_stl(mesh)
        except subprocess.TimeoutExpired as exc:
            raise ValueError("STEP conversion timed out. Try exporting a simpler part.") from exc
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError("Could not convert the STEP file. Export a valid STEP solid.") from exc


def load_mesh(path) -> np.ndarray:
    """Return triangles in mm, using placed coordinates for 3MF."""
    suffix = Path(path).suffix.lower()
    if suffix == ".stl":
        triangles = read_stl(path)
    elif suffix == ".3mf":
        part = read_3mf(path)
        triangles = part.triangles_cad @ part.build_rotation.T + part.translation
    elif suffix in (".step", ".stp"):
        triangles = read_step(path)
    else:
        raise ValueError("Expected an STL, 3MF or STEP file")
    if not np.isfinite(triangles).all():
        raise ValueError("Mesh contains non-finite coordinates")
    return triangles


def rotation_to_z(b: np.ndarray) -> np.ndarray:
    """Return the rotation from CAD to build coordinates."""
    b = np.asarray(b, float)
    if b.shape != (3,) or not np.isfinite(b).all() or not np.linalg.norm(b):
        raise ValueError("Build direction must be a nonzero finite vector")
    b = b / np.linalg.norm(b)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(b, z)
    c = float(np.dot(b, z))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (v @ v))


@dataclass
class VoxelModel:
    mask: np.ndarray
    origin: np.ndarray
    h: float
    R: np.ndarray
    layer_mm: float | None = None

    @property
    def spacing(self):
        return np.array([self.h, self.h, self.h if self.layer_mm is None else self.layer_mm])

    def centers_build(self, idx: np.ndarray) -> np.ndarray:
        return self.origin + (idx + 0.5) * self.spacing

    def to_cad(self, pts_build: np.ndarray) -> np.ndarray:
        return pts_build @ self.R


def _grid_for_bounds(lo, hi, h, layer_mm=None, pad=2):
    spacing = np.array([h, h, h if layer_mm is None else layer_mm])
    origin = (np.floor(lo / spacing) - pad) * spacing
    if layer_mm is not None:
        # Align the first nominal layer with the bottom of a translated part.
        origin[2] = lo[2] - pad * layer_mm
    cells = np.ceil((hi - origin) / spacing) + pad
    if not np.isfinite(cells).all() or np.any(cells < 1) or cells.prod() > 10_000_000:
        raise ValueError("Voxel grid too large. Increase voxel size or check mesh units.")
    return origin, cells.astype(int)


def voxelize_mesh(tris_cad: np.ndarray, R: np.ndarray, h: float, grid=None, *, layer_mm=None) -> VoxelModel:
    """Fill a closed mesh using ray parity along the build axis."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Voxel size must be positive and finite")
    dz = h if layer_mm is None else layer_mm
    if not np.isfinite(dz) or dz <= 0:
        raise ValueError("Layer spacing must be positive and finite")
    if not len(tris_cad) or not np.isfinite(tris_cad).all():
        raise ValueError("Mesh must contain finite coordinates")
    T = tris_cad.reshape(-1, 3) @ R.T
    T = T.reshape(-1, 3, 3)
    if grid is None:
        lo, n = _grid_for_bounds(T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0), h, layer_mm)
    else:
        lo, n = np.asarray(grid[0], float), np.asarray(grid[1], int)
    eps = h * 1e-4 * math.pi / 3
    ox, oy = lo[0] + 0.5 * h + eps, lo[1] + 0.5 * h + eps * 0.7
    x, y, zz = T[:, :, 0], T[:, :, 1], T[:, :, 2]
    i0 = np.maximum(np.ceil((x.min(1) - ox) / h).astype(int), 0)
    i1 = np.minimum(np.floor((x.max(1) - ox) / h).astype(int), n[0] - 1)
    j0 = np.maximum(np.ceil((y.min(1) - oy) / h).astype(int), 0)
    j1 = np.minimum(np.floor((y.max(1) - oy) / h).astype(int), n[1] - 1)
    ni = np.maximum(i1 - i0 + 1, 0)
    nj = np.maximum(j1 - j0 + 1, 0)
    cnt = ni * nj
    keep = cnt > 0
    tri_ids = np.nonzero(keep)[0]
    cols_i, cols_j, zs = [], [], []

    csum = np.cumsum(cnt[tri_ids])
    start = 0
    block = 2_000_000
    while start < len(tri_ids):
        base = csum[start - 1] if start > 0 else 0
        stop = int(np.searchsorted(csum, base + block, side="right"))
        stop = max(stop, start + 1)
        tid = tri_ids[start:stop]
        c = cnt[tid]
        rep = np.repeat(np.arange(len(tid)), c)
        off = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        nj_r = nj[tid][rep]
        ci = i0[tid][rep] + off // nj_r
        cj = j0[tid][rep] + off % nj_r
        px = ox + ci * h
        py = oy + cj * h
        t = tid[rep]
        x0, y0 = x[t, 0], y[t, 0]
        x1, y1 = x[t, 1], y[t, 1]
        x2, y2 = x[t, 2], y[t, 2]
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok = np.abs(d) > 1e-18
        d = np.where(ok, d, 1.0)
        l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / d
        l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / d
        l2 = 1 - l0 - l1
        ins = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        zc = l0 * zz[t, 0] + l1 * zz[t, 1] + l2 * zz[t, 2]
        cols_i.append(ci[ins]); cols_j.append(cj[ins]); zs.append(zc[ins])
        start = stop
    if not cols_i:
        return VoxelModel(np.zeros(n, dtype=bool), lo, h, R, layer_mm)
    ci = np.concatenate(cols_i); cj = np.concatenate(cols_j); zc = np.concatenate(zs)
    col = ci * n[1] + cj
    order = np.lexsort((zc, col))
    col, zc, ci, cj = col[order], zc[order], ci[order], cj[order]

    _, first, counts = np.unique(col, return_index=True, return_counts=True)
    odd = counts % 2 == 1
    if odd.any():
        raise ValueError("Odd number of ray intersections. Check mesh closure.")
    rank = np.arange(len(col)) - np.repeat(first, counts)
    enter = rank % 2 == 0
    idx_e = np.nonzero(enter)[0]
    z0 = zc[idx_e]; z1 = zc[idx_e + 1]
    # Include centers coincident with an exterior face despite ray interpolation noise.
    k0 = np.ceil((z0 - lo[2]) / dz - 0.5 - 1e-9).astype(int)
    k1 = np.floor((z1 - lo[2]) / dz - 0.5 + 1e-9).astype(int)
    valid = k1 >= k0
    I, J = ci[idx_e][valid], cj[idx_e][valid]
    k0, k1 = np.clip(k0[valid], 0, n[2]), np.clip(k1[valid] + 1, 0, n[2])
    diff = np.zeros((n[0], n[1], n[2] + 1), dtype=np.int32)
    np.add.at(diff, (I, J, k0), 1)
    np.add.at(diff, (I, J, k1), -1)
    mask = np.cumsum(diff, axis=2, dtype=np.int32)[:, :, :n[2]] > 0
    return VoxelModel(mask, lo, h, R, layer_mm)
