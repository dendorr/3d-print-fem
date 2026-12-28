# 3D Print FEM

Estimates where an FDM printed part breaks, at what load, and which print settings make it stronger. It slices the
part with your local Bambu Studio, computes how warm each layer was when the next one went on, and runs a finite
element model of the printed walls, skins and infill. Everything runs on your computer. Nothing is sent to a printer.

**The numbers are estimates.** Against published tests the predictions were 0.5 to 1.5 times the measured break
load. Keep a safety factor of 2 to 3 and break a test print before you rely on a part.

## Run

Install Python 3.11 or later and Bambu Studio. In this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.bat
```

The app opens in your browser and serves only your computer. Keep the terminal open; Ctrl+C stops it.
`run.bat` selects the printer named in the `FEM_PRINTER` variable or in `.venv\printer.txt`.

Without Bambu Studio's slicer (profiles are still needed, see `--profiles`) walls, skins and infill are approximated,
layer times and fan are estimated, support material is not sliced and there are no toolpaths. The result says so.

## Use

1. Open a closed STL or 3MF with one solid, in millimetres, or a STEP file (needs the SolidCraft CLI).
   "Example part" loads a built-in lug with two screws and a pin hole.
2. Choose printer, filament and process, which side faces up, and any settings you want to change.
3. Say what holds the part: a clamped face, screws in detected holes, or resting on a table.
4. Add load cases: a force on a face, a force on a hole, or a torque. Optionally a number of load cycles.
5. **Analyze** gives the result. **Compare** runs several setting changes. **Improve** searches for the lightest
   settings that reach your target (10 minutes or more) and returns Bambu Studio process and filament presets.

You can attach your own sliced `.gcode.3mf` (same orientation). It is used when the settings match it.

More infill is not automatically better: dense infill and long cold layers can raise the risk of layers splitting.

## Command line

```powershell
python -m fdmfem --list
python -m fdmfem --list "Bambu Lab H2S 0.4 nozzle"
python -m fdmfem case.json
```

`case.json` is the request the app sends. `model` (and optional `gcode`, `material_file`) are paths relative to it.

```json
{
  "model": "bracket.stl",
  "printer": "Bambu Lab H2S 0.4 nozzle",
  "filament": "Bambu PETG Basic @BBL H2S",
  "process": "0.20mm Standard @BBL H2S",
  "target": 2,
  "build_direction": [0, 0, 1],
  "supports": [{"type": "face", "face": "X-"}],
  "cases": [{"name": "Pull down", "cycles": null, "R": 0,
             "loads": [{"type": "face", "face": "X+", "force_n": [0, 0, -25]}]}],
  "settings": {"wall_loops": 3, "sparse_infill_density": 0.25},
  "quality": "standard"
}
```

- Faces are `X-`, `X+`, `Y-`, `Y+`, `Z-`, `Z+` or a box `[[x,y,z],[x,y,z]]`.
- Supports: `face`, `box`, `screw` (`hole` number), `table` (`face`, `bonded`).
- Loads: `face` and `hole` take `force_n` (total newtons); `torque` takes `face`, `moment_nm`, `axis`.
- `quality` is `draft`, `standard` or `fine`; `voxel_mm` sets the cell size instead.
- Add `"variants": [{"wall_loops": 4}, {"sparse_infill_density": 0.4}]` to compare.

## Reading the result

| Field | Meaning |
|---|---|
| `safety_factor` | Break load divided by your load, lowest of the two mesh sizes |
| `safety_range`, `spread_pct`, `reliable` | How much the two mesh sizes agree |
| `interlayer_safety_factor` | The same for splitting between layers only |
| `mode`, `phase`, `critical_point_mm`, `crack_normal` | What breaks, in which material, where (your model's coordinates) |
| `cases[].break_load`, `cycles_to_failure` | Per load case |
| `thermal.bond_min` | Weakest layer weld, 1 = like the data sheet |
| `thermal.risk` | Risk of layers splitting as the part cools |
| `mass_g`, `support_g`, `print_time_s` | From the slicer when available |
| `warnings` | Read them |

## Material data and calibration

[mechanics.json](fdmfem/mechanics.json) holds data sheet values and estimates, matched by filament ID. To measure your
own filament, print the test bars and load the resulting `material.json` in the app or as `material_file`:

```powershell
python -m fdmfem.coupons export DIR
python -m fdmfem.coupons fit DIR\results.json
```

## Limits

- Linear elasticity on voxels up to first failure. No plasticity, creep, impact, buckling or large deflection.
- Screws have no preload or friction. Perfectly clamped faces are stiffer than real ones.
- Thin sections (under 3 cells) and sharp corners make the result depend on the cell size.
- Infill is averaged, not modelled line by line. Below 5% it is computed as 5%.
- Temperature, humidity in service and defects such as seams or under-extrusion are not measured.
- Uploads are limited to 64 MiB; one calculation runs at a time.

## Tests

```powershell
python -m unittest discover -s tests
```

Tests that need Bambu Studio are skipped without it.

## License

[MIT](LICENSE). Not affiliated with Bambu Lab.
