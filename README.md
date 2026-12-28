# REA FEM

Compare print settings for one FDM part under a static load. The app reads local Bambu Studio profiles and runs a voxel finite element model. All processing is local.

## Run on Windows

Install Python 3.11 or later and Bambu Studio. Open a terminal in this directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.bat
```

The launcher starts a loopback server and opens the 3D workspace in your browser. Keep the terminal open while you work. Stop the server with Ctrl+C. The last eight uploaded models are held in a temporary directory until normal shutdown. The upload limit is 64 MiB per file. Set REA_PRINTER to an exact machine profile name or put that name in .venv/printer.txt when using run.bat.

The example is a synthetic perforated bracket. The app solves it with an available material record when possible. Its loads and restraints are cleared when you open your own part.

Open a closed STL in millimeters, a 3MF with one printable solid, or a STEP file (.step or .stp) with one closed solid. STEP import uses the local SolidCraft CLI to tessellate the solid in millimeters. Install SolidCraft in its default Windows location or put `solidcraft-cli` on PATH. Orient the part for printing before export. The build axis is +Z. A 3MF uses its placed geometry. Export a plain mesh without modifiers, overlapping components, negative volumes or supports. Embedded print settings are ignored.

1. Choose a printer with nozzle diameter, a compatible filament and a process.
2. Select the fixed and loaded faces. X- selects only exposed voxel faces on the minimum X plane. A curved end may touch the plane at just one cell. Use explicit regions in a JSON case when that selection is inappropriate.
3. Enter the total force in newtons as three comma-separated components. For example, `0,0,-20` applies 20 N downward, spread uniformly over the selected faces. Fixed nodes are clamped in all directions.
4. Set the required safety factor and voxel size. The extra wall counts and fill percentages are editable search values. Leave both blank to run the selected profile alone.
5. Choose **Compare settings**. The report identifies the lowest estimated part mass among trials meeting the target. An empty recommendation means no trial qualified. Apply the reported wall count, fill percentage and pattern to the named process in Studio, then inspect the sliced part. The app never sends commands to a printer.

## Inspect the solution

Drag to orbit, shift-drag to pan and scroll to zoom. Double click to fit. With keyboard focus on the canvas, use the arrows, +, - and Home. Click an element to inspect its center values. On an outer plane the probe can assign that entire plane as the fixed or loaded region.

The field selector switches between geometry, von Mises stress, displacement magnitude, safety factor, signed Z normal stress and shear magnitude on Z planes. Stresses are effective cell averages in MPa. The safety factor uses the weakest local phase. Red denotes low safety or the high end of the selected stress scale. A greater-than-or-equal sign marks saturation of the safety color scale. The values in the probe remain uncapped. The mesh control outlines element faces. The shape control amplifies interpolated center displacements by the factor shown in the footer.

Drag the Z slider to reveal internal cells. **Critical section** exposes the cell with the lowest safety factor. With **Resolve nominal print layers** enabled, run the analysis again to use the selected process layer height in Z. XY resolution remains adjustable. Solid skin directions alternate by layer. The preview before solving uses cubic cells. The model assumes perfect bonding at a constant nominal pitch. It does not reconstruct the first layer, adaptive heights or toolpaths. Z shear is a stress estimate, not a crack or delamination prediction.

Use **Compare settings** to solve all requested candidates and **View** to calculate the field for a specific row. Save the JSON report for that view. It contains the chosen inputs, field columns, grid origin and spacing. Cell indices start at zero and the probe displays one-based section numbers.

## Command line

```powershell
python -m fdmfem --list
python -m fdmfem --list "Bambu Lab H2S 0.4 nozzle"
python -m fdmfem case.json
python -m unittest discover -s tests
```

Use `--profiles PATH` to select a directory containing BBL.json and the BBL profile tree. By default the app looks for the local system catalog before the bundled [Bambu Studio profiles](https://github.com/bambulab/BambuStudio/tree/master/resources/profiles). It resolves inherited settings and filters explicit compatibility lists. Profiles requiring Studio expressions are excluded. Multi-extruder fit uses the common build area. This is a size check and does not plan bed placement or tool clearance.

Example case for a synthetic cantilever, with paths relative to the case file

```json
{
  "model": "beam.stl",
  "printer": "Bambu Lab H2S 0.4 nozzle",
  "filament": "Bambu PETG Basic @BBL H2S",
  "process": "0.20mm Standard @BBL H2S",
  "fixed": "X-",
  "loaded": "X+",
  "force_n": [0, 0, -12],
  "target": 1.5,
  "voxel_mm": 1,
  "walls": [3, 5],
  "infill_pct": [30, 60]
}
```

Add `"layer_resolved": true` to enable nominal layer spacing. Either surface can instead be an axis-aligned box such as `[[0,0,0],[1,10,6]]` in mm. Boxes select exposed face centers inclusively. Fixed and loaded regions must have disjoint nodes. The solver requires a single connected mesh and limits the solve to 100,000 solid cells.

## Mechanical data

Printer presets supply processing parameters and density. [mechanics.json](fdmfem/mechanics.json) contains unverified estimates for three PETG products, bead conversion factors and infill power laws. Match by filament ID. Missing data stops analysis. To use measured values, select a local JSON file or set `"material_file": "measurements.json"`. Use an object keyed by the exact ID displayed in the missing-data message. Each record requires `name`, `source`, `E_xy`, `E_z`, `sigma_xy` and `sigma_z`. The last four fields are tensile moduli and strengths of printed coupons in MPa. Optional bead fields override the estimates in the database. Only use materials for which a linear orthotropic model is appropriate.

## Interpretation

The model estimates wall and skin fractions, homogenizes infill and solves linear elasticity with eight-node hexahedra. The safety factor is the lowest Tsai-Wu load multiplier at sampled cell centers. Displacement is the maximum nodal magnitude. The report includes the critical cell, selected regions, inputs and trials. Mass excludes support material.

The search keeps orientation, layer height, cooling and temperatures fixed. A 100% trial uses a rectilinear pattern and the same homogenization law as other rectilinear densities. Dense infill estimates are uncalibrated. Thermal history, seam defects, contact, fastener preload, impacts and fatigue are outside this model. No G-code is simulated.

Repeat with smaller voxels and check that thin features remain present, the selected surfaces are appropriate and the ranking is stable. Peak stress at a clamp can be mesh dependent. Validate with physical tests before relying on the result for a load-bearing part.
