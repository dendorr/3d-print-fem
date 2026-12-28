"""Run a JSON case or open the local desktop app."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import analysis
from .profiles import Catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", type=Path,
                        help="JSON request as sent to /api/analyze (or /api/compare), with model as a file path")
    parser.add_argument("--profiles", help="Directory containing BBL.json")
    parser.add_argument("--list", nargs="?", const="", metavar="PRINTER",
                        help="List printers or show compatible presets for a printer")
    args = parser.parse_args()
    try:
        catalog = Catalog(args.profiles)
        if args.list is not None:
            output = catalog.printers() if not args.list else dict(
                filaments=catalog.filaments(args.list), processes=catalog.processes(args.list),
                volume_mm=catalog.volume(args.list))
        elif args.case:
            case = json.loads(args.case.read_text(encoding="utf-8-sig"))
            if not isinstance(case, dict):
                raise ValueError("Expected a JSON case object")
            for key in ("model", "material_file", "gcode"):
                if case.get(key):
                    case[key] = str(args.case.parent / case[key])
            calculate = analysis.compare if "variants" in case else analysis.run

            def progress(text, fraction):
                print(f"{fraction:4.0%}  {text}", file=sys.stderr, flush=True)

            with TemporaryDirectory(prefix="3d-print-fem-") as directory:
                output = calculate(catalog, case, workdir=directory, progress=progress)
            # The cell field and the viewer id only mean something in the app.
            output.pop("field", None)
            output.pop("study", None)
        else:
            from .studio import launch
            launch(catalog)
            return
        print(json.dumps(output, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as exc:
        sys.exit(f"Analysis unavailable: {exc}")


if __name__ == "__main__":
    main()
