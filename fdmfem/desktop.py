"""Local desktop interface for static screening."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .analysis import compare
from .materials import material_for


def summary(report):
    best = report["recommendation"]
    lines = [report["printer"], report["filament"], report["process"], "",
             (f"Lightest passing trial: {best['walls']} walls, {best['infill_pct']:g}% {best['pattern']}"
              if best else "No trial reached the required safety factor."),
             f"Layer {report['layer_mm']:g} mm   |   {report['elements']:,} cells",
             f"Required safety factor: {report['target']:g}   |   Force (N): {report['force_n']}",
             "Keep the other process and filament settings unchanged." if best else "Review the design or search range.", "",
             "Walls   Fill      Mass    Safety    Max travel   Phase   Result   Pattern"]
    for row in report["candidates"]:
        lines.append(f"{row['walls']:>5} {row['infill_pct']:>5g}% {row['mass_g']:>8.2f} g"
                     f" {row['safety_factor']:>7.3f} {row['displacement_mm']:>9.4f} mm"
                     f"   {row['phase']:<7} {'pass' if row['meets_target'] else 'below':<8} {row['pattern']}")
    return "\n".join(lines + ["", report["material"]["source"], report["scope"]])


def launch(catalog):
    root = tk.Tk()
    root.title("REA FEM   /   Static analysis")
    frame = ttk.Frame(root, padding=18)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)
    fields = {}
    report = None
    status = tk.StringVar(value=f"Bambu Studio profiles {catalog.version}")
    pool = ThreadPoolExecutor(max_workers=1)

    def field(key, label, initial="", choices=None, extension=None):
        row = len(fields)
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 14), pady=3)
        widget = (ttk.Entry(frame) if choices is None else
                  ttk.Combobox(frame, values=choices, state="readonly"))
        widget.grid(row=row, column=1, sticky="ew", pady=3)
        if initial:
            widget.insert(0, initial)
        fields[key] = widget
        if extension:
            def browse():
                path = filedialog.askopenfilename(filetypes=[(label, extension)])
                if path:
                    widget.delete(0, "end")
                    widget.insert(0, path)
            ttk.Button(frame, text="Browse", command=browse).grid(row=row, column=2, padx=(6, 0))

    field("model", "Part in mm", extension="*.stl *.3mf")
    field("printer", "Printer and nozzle", choices=catalog.printers())
    field("filament", "Filament", choices=[])
    field("process", "Process", choices=[])
    field("material_file", "Local data (optional)", extension="*.json")
    faces = ["X-", "X+", "Y-", "Y+", "Z-", "Z+"]
    field("fixed", "Fixed outer face", choices=faces)
    field("loaded", "Loaded outer face", choices=faces)
    field("force_n", "Total force X, Y, Z (N)")
    field("target", "Required safety factor", "1.5")
    field("voxel_mm", "Voxel size (mm)", "1")
    field("walls", "Extra wall counts", "3, 5")
    field("infill_pct", "Extra infill (%)", "30, 60")
    actions = ttk.Frame(frame)
    actions.grid(row=len(fields), columnspan=3, sticky="ew", pady=8)
    text = tk.Text(frame, width=84, height=16, wrap="word", padx=10, pady=10, state="disabled")
    text.grid(row=len(fields)+1, columnspan=3, sticky="nsew")
    frame.rowconfigure(len(fields)+1, weight=1)
    ttk.Label(frame, textvariable=status).grid(row=len(fields)+2, columnspan=3, sticky="w")

    def display(value):
        text.configure(state="normal")
        text.delete("1.0", "end")
        text.insert("1.0", value)
        text.configure(state="disabled")

    def select(event):
        name = event.widget.get()
        for key in ("filament", "process"):
            fields[key].set("")
            fields[key]["values"] = ()
        try:
            fields["filament"]["values"] = catalog.filaments(name)
            fields["process"]["values"] = catalog.processes(name)
            status.set(f"Usable volume in mm: {catalog.volume(name)}")
        except (ValueError, KeyError, OSError) as exc:
            messagebox.showerror("Profile error", str(exc))

    def save():
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Report", "*.json")])
        if path:
            try:
                Path(path).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            except (OSError, ValueError) as exc:
                messagebox.showerror("Save failed", str(exc))

    def check_material(event):
        if not fields["filament"].get() or not fields["process"].get():
            return
        try:
            config = catalog.settings(*(fields[key].get() for key in ("printer", "filament", "process")))
            material = material_for(config, fields["material_file"].get())
            status.set(f"{material.name}   |   {material.density:g} g/cm³   |   {material.source}")
        except (ValueError, KeyError, OSError) as exc:
            status.set(str(exc))

    def run():
        case = {k: w.get().strip() for k, w in fields.items()}
        for key in ("model", "printer", "filament", "process", "fixed", "loaded", "force_n"):
            if not case[key]:
                fields[key].focus_set()
                status.set(f"Missing input: {key}")
                return
        try:
            for k, convert in (("walls", int), ("infill_pct", float), ("force_n", float)):
                case[k] = [convert(x) for x in case[k].split(",")] if case[k] else []
            for k in ("target", "voxel_mm"):
                case[k] = float(case[k])
        except ValueError:
            status.set("Check numeric inputs. Separate values with commas and use decimal points.")
            return
        progress = ["Preparing mesh..."]
        controls = [w for w in frame.winfo_children() if isinstance(w, (ttk.Entry, ttk.Button))]
        for w in controls:
            w.state(["disabled"])
        start.configure(state="disabled")
        export.configure(state="disabled")
        display("")
        job = pool.submit(compare, catalog, **case, progress=progress.append)

        def poll():
            nonlocal report
            if not job.done():
                status.set(progress[-1])
                root.after(150, poll)
                return
            start.configure(state="normal")
            for w in controls:
                w.state(["!disabled"])
            if job.exception():
                display(str(job.exception()))
                status.set("Analysis stopped")
                return
            report = job.result()
            display(summary(report))
            export.configure(state="normal")
            status.set("Completed. Check the selected surfaces before relying on these estimates.")
        poll()

    fields["printer"].bind("<<ComboboxSelected>>", select)
    for key in ("filament", "process"):
        fields[key].bind("<<ComboboxSelected>>", check_material)
    start = ttk.Button(actions, text="Compare settings", command=run)
    start.pack(side="left")
    export = ttk.Button(actions, text="Save report", command=save, state="disabled")
    export.pack(side="right")
    display("Select a single solid. X- means the minimum X face of the voxel mesh.\n"
            "Only exposed faces on that extreme plane are selected.\n\n"
            "The original profile is always included. Extra values form a search grid.\n"
            "This is a static estimate. Fatigue life is not predicted.")
    root.mainloop()
    pool.shutdown(wait=False)
