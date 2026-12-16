"""Estimated orthotropic bead and homogenized infill properties in MPa."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


_DATABASE = json.loads(Path(__file__).with_name("mechanics.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Material:
    name: str
    density: float
    E_xy: float
    E_z: float
    sigma_xy: float
    sigma_z: float
    source: str = "User supplied"
    # Estimated bead ratios from the original model, not measured strengths.
    k_E2: float = _DATABASE["bead"]["k_E2"]
    k_E1: float = _DATABASE["bead"]["k_E1"]
    nu12: float = _DATABASE["bead"]["nu12"]
    nu13: float = _DATABASE["bead"]["nu13"]
    nu23: float = _DATABASE["bead"]["nu23"]
    k_X1: float = _DATABASE["bead"]["k_X1"]
    k_Y2: float = _DATABASE["bead"]["k_Y2"]
    k_comp: float = _DATABASE["bead"]["k_comp"]
    k_S12: float = _DATABASE["bead"]["k_S12"]
    k_Sint: float = _DATABASE["bead"]["k_Sint"]
    fill_solid: float = _DATABASE["bead"]["fill_solid"]

    def bead_stiffness(self) -> np.ndarray:
        """Local bead stiffness (Voigt 11,22,33,23,13,12)."""
        E1 = self.k_E1 * self.E_xy
        E2 = self.k_E2 * self.E_xy
        E3 = self.E_z
        G12 = self.E_xy / (2 * (1 + self.nu12)) * 0.9
        G13 = self.E_z / (2 * (1 + self.nu13))
        G23 = G13
        return orthotropic_C(E1, E2, E3, self.nu12, self.nu13, self.nu23, G23, G13, G12)

    def bead_strengths(self, interlayer: float = 1.0, env: float = 1.0) -> np.ndarray:
        """[Xt, Xc, Yt, Yc, Zt, Zc, S23, S13, S12] in MPa."""
        Xt = self.k_X1 * self.sigma_xy
        Zt = min(self.sigma_z * interlayer, 0.95 * Xt)
        Yt = max(self.k_Y2 * self.sigma_xy, min(Zt, 0.95 * Xt))
        Xc = self.k_comp * Xt
        Yc = self.k_comp * self.sigma_xy
        Zc = self.k_comp * self.sigma_xy
        Sint = self.k_Sint * Zt
        S12 = self.k_S12 * self.sigma_xy
        return env * np.array([Xt, Xc, Yt, Yc, Zt, Zc, Sint, Sint, S12])


def orthotropic_C(E1, E2, E3, nu12, nu13, nu23, G23, G13, G12) -> np.ndarray:
    S = np.zeros((6, 6))
    S[0, 0] = 1 / E1
    S[1, 1] = 1 / E2
    S[2, 2] = 1 / E3
    S[0, 1] = S[1, 0] = -nu12 / E1
    S[0, 2] = S[2, 0] = -nu13 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3] = 1 / G23
    S[4, 4] = 1 / G13
    S[5, 5] = 1 / G12
    return np.linalg.inv(S)


def material_for(config, custom=None):
    """Match by vendor filament ID. A local file may supply additional measurements."""
    fid = config.get("filament_id")
    if isinstance(fid, list):
        fid = fid[0] if len(fid) == 1 else None
    if not isinstance(fid, str) or not fid.strip():
        raise ValueError("Missing or ambiguous filament ID.")
    records = _DATABASE["materials"]
    if custom:
        extra = json.loads(Path(custom).read_text(encoding="utf-8-sig"))
        if not isinstance(extra, dict) or fid not in extra:
            raise ValueError(f"Local data must include filament ID {fid}.")
        records = extra
    if fid not in records:
        raise ValueError(f"No mechanical data for {fid}. Select a local material JSON file.")
    row = records[fid]
    try:
        density = config["filament_density"]
        if isinstance(density, list):
            density = density[0]
        if not all(isinstance(row[k], str) and row[k].strip() for k in ("name", "source")):
            raise ValueError
        values = {k: float(row[k]) for k in ("E_xy", "E_z", "sigma_xy", "sigma_z")}
        ratios = {k: float(row.get(k, default)) for k, default in _DATABASE["bead"].items()}
        mat = Material(row["name"], float(density), **values, source=row["source"], **ratios)
        scalars = [*values.values(), mat.density, *(v for k, v in ratios.items() if not k.startswith("nu"))]
        if not all(np.isfinite(v) and v > 0 for v in scalars):
            raise ValueError
        if mat.fill_solid > 1 or not all(0 <= v < 1 for v in (mat.nu12, mat.nu13, mat.nu23)):
            raise ValueError
        np.linalg.cholesky(mat.bead_stiffness())
    except (KeyError, TypeError, IndexError, ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"Invalid mechanical data or density for {fid}.") from exc
    return mat


def infill_C_and_strength(mat, rho, pattern, interlayer=1., env=1.):
    """Power-law scaling of stiffness and strength with relative density."""
    if pattern not in _DATABASE["infill"]:
        raise ValueError(f"No infill model for {pattern}. Select a supported process.")
    p = _DATABASE["infill"][pattern]
    CEx, nEx, CEz, nEz, Csx, nsx, Csz, nsz = p
    rho = float(np.clip(rho, 0.0, 1.0))
    Ein_s = 0.5 * (mat.k_E1 + mat.k_E2) * mat.E_xy
    Ex = max(CEx * rho ** nEx * Ein_s, 1e-3 * Ein_s)
    Ez = max(CEz * rho ** nEz * mat.E_z, 1e-3 * mat.E_z)
    Gxy = Ex / 2.7
    Gz = min(Ex, Ez) / 2.7
    C = orthotropic_C(Ex, Ex, Ez, 0.30, 0.30 * min(1., Ex / Ez), 0.30 * min(1., Ex / Ez), Gz, Gz, Gxy)
    b = mat.bead_strengths(interlayer, env)
    sx = Csx * rho ** nsx
    sz = Csz * rho ** nsz
    s_in = 0.5 * (b[0] + b[2]) * sx
    s_in_c = 0.5 * (b[1] + b[3]) * sx
    s_z = b[4] * sz
    s_z_c = b[5] * sz
    s_sh = 0.5 * (b[8] + b[6]) * min(sx, sz)
    S = np.array([s_in, s_in_c, s_in, s_in_c, s_z, s_z_c, s_sh, s_sh, s_sh])
    return C, np.maximum(S, 1e-3)
