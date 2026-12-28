"""Loopback-only web interface for one local FEM session."""
import base64
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
from tempfile import TemporaryDirectory
from threading import Event, Lock
import time
from urllib.parse import parse_qs, urlsplit
import webbrowser
import zipfile

import numpy as np

from . import analysis, gcode
from .geometry import MESH_EXTENSIONS, load_mesh, voxelize_mesh
from .holes import find_holes
from .materials import material_for

_WEB = Path(__file__).with_name("web")
_ASSETS = {"/": "text/html", "/index.html": "text/html", "/app.js": "text/javascript",
           "/viewer.js": "text/javascript", "/style.css": "text/css"}
_ASSETS |= {f"/scene/{p.name}": "text/javascript" for p in (_WEB / "scene").glob("*.js")}
_UPLOAD_LIMIT = 64 * 1024**2
_GCODE_LIMIT = 512 * 1024**2  # unpacked: parsing keeps every road in memory
_STUDIES, _MODELS, _SLICES = 3, 8, 24  # kept in this session
_CALCULATIONS = {"/api/slice": "slice_study", "/api/analyze": "run", "/api/compare": "compare",
                 "/api/optimize": "optimize_study"}


class Busy(Exception):
    pass


def _profiles(catalog, printer):
    filaments = catalog.filaments(printer)
    processes = catalog.processes(printer)
    supported = []
    presets = catalog._presets("filament")
    for name in filaments:
        try:
            material_for(presets[name])
        except ValueError:
            continue
        supported.append(name)
    machine = catalog._machine(printer)
    default = machine.get("default_print_profile")
    defaults = machine.get("default_filament_profile", [])
    if isinstance(defaults, str):
        defaults = [defaults]
    return dict(filaments=filaments, processes=processes, volume=catalog.volume(printer),
                supported=supported, default_process=default if default in processes else None,
                default_filament=next((f for f in defaults if f in filaments), None))


def _triangles(triangles):
    return dict(triangles=base64.b64encode(np.asarray(triangles, "<f4").tobytes()).decode("ascii"))


class Studio(ThreadingHTTPServer):
    request_queue_size = 64  # the default of 5 refuses some of the modules a browser loads at once
    daemon_threads = False

    def __init__(self, catalog, directory):
        self.catalog = catalog
        self.directory = Path(directory)
        self.models = {}    # token -> [mesh path, attached G-code path or None]
        self.studies = {}   # id -> dict(triangles, print, bond)
        self.state = Lock()       # models and studies
        self.working = Lock()     # one calculation at a time
        self.cancelled = Event()
        self.job = None           # (text, fraction, start time) of the running calculation
        super().__init__(("127.0.0.1", 0), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host

    def model(self, token):
        with self.state:
            if not isinstance(token, str) or token not in self.models:
                raise ValueError("Model missing or expired. Upload the part again.")
            return self.models[token]

    def upload(self, name, data):
        suffix = Path(name).suffix.lower()
        if suffix not in MESH_EXTENSIONS:
            raise ValueError("Choose an STL, 3MF or STEP (.step, .stp) file.")
        token = secrets.token_urlsafe(24)
        path = self.directory / (token + suffix)
        path.write_bytes(data)
        try:
            triangles = load_mesh(path)
            low, high = triangles.reshape(-1, 3).min(0), triangles.reshape(-1, 3).max(0)
            if np.any(high <= low) or not np.isfinite(high - low).all():
                raise ValueError("The part must have positive dimensions along all three axes.")
        except Exception:
            path.unlink(missing_ok=True)
            raise
        try:
            holes = [asdict(hole) for hole in find_holes(triangles)]
        except (ValueError, IndexError, np.linalg.LinAlgError):
            holes = []  # an odd tessellation must not block the upload
        # Bound disk usage while allowing several open tabs.
        with self.state:
            if len(self.models) >= _MODELS:
                for old in self.models.pop(next(iter(self.models))):
                    if old:
                        old.unlink(missing_ok=True)
            self.models[token] = [path, None]
        return dict(model=token, size=(high - low).tolist(), min=low.tolist(), max=high.tolist(), holes=holes)

    def attach(self, name, token, data):
        """The user's own sliced file for a model, in the orientation it will be analysed in."""
        entry = self.model(token)
        if not name.lower().endswith((".gcode", ".gcode.3mf")):
            raise ValueError("Choose a sliced .gcode.3mf or .gcode file from Bambu Studio.")
        suffix = ".gcode.3mf" if name.lower().endswith("3mf") else ".gcode"
        path = self.directory / (secrets.token_urlsafe(24) + suffix)
        path.write_bytes(data)
        try:
            if zipfile.is_zipfile(io.BytesIO(data)):
                with zipfile.ZipFile(path) as archive:
                    if sum(f.file_size for f in archive.infolist() if f.filename.endswith(".gcode")) > _GCODE_LIMIT:
                        raise ValueError("The sliced plate is too large to read.")
            printed = gcode.load_print(path)
        except (zipfile.BadZipFile, KeyError, IndexError) as exc:
            path.unlink(missing_ok=True)
            raise ValueError("The file is not a readable sliced plate.") from exc
        except Exception:
            path.unlink(missing_ok=True)
            raise
        with self.state:
            if entry[1]:
                entry[1].unlink(missing_ok=True)
            entry[1] = path
        return dict(layers=len(printed.layer_top), mass_g=printed.mass_g, print_time_s=printed.print_time_s)

    def keep(self, study, design):
        record = dict(triangles=design.build.astype(np.float32), print=design.print,
                      bond=design.layers["bond"].round(4).tolist())
        with self.state:
            self.studies[study] = record
            while len(self.studies) > _STUDIES:
                del self.studies[next(iter(self.studies))]

    def study(self, token):
        with self.state:
            if token not in self.studies:
                raise ValueError("That result expired. Run the analysis again.")
            return self.studies[token]

    def surface(self, query):
        if "study" in query:
            return _triangles(self.study(query["study"][0])["triangles"])
        return _triangles(load_mesh(self.model(query["model"][0])[0]))

    def toolpaths(self, token):
        record = self.study(token)
        if record["print"] is None:
            raise ValueError("No toolpaths for this result: Bambu Studio was not found. Attach your sliced file.")
        payload = record["print"].toolpaths()
        for layer, bond in zip(payload["layers"], record["bond"]):
            layer["bond"] = bond
        return payload

    def progress(self):
        job = self.job
        if job is None:
            return dict(busy=False, text="", fraction=0.0, elapsed_s=0.0)
        return dict(busy=True, text=job[0], fraction=job[1], elapsed_s=round(time.monotonic() - job[2], 1))

    def cancel(self):
        busy = self.job is not None
        if busy:
            self.cancelled.set()
        return dict(cancelled=busy)

    def calculate(self, route, params):
        if not isinstance(params, dict):
            raise ValueError("Expected a JSON object.")
        # Only the server may name files.
        if params.keys() & {"gcode", "material_file"}:
            raise ValueError("Unknown request field.")
        path, sliced = self.model(params.get("model"))
        if route == "/api/preview":
            mesh = voxelize_mesh(load_mesh(path), np.eye(3), params["voxel_mm"])
            if not 0 < mesh.mask.sum() <= analysis.MAX_CELLS:
                raise ValueError("Adjust voxel size to use 1 to 100,000 solid cells.")
            indices = np.argwhere(mesh.mask)
            start = indices.min(axis=0)
            return dict(field=dict(origin=(mesh.origin + start * mesh.spacing).tolist(),
                                   spacing=mesh.spacing.tolist(), cells=(indices - start).tolist()))
        request = {**params, "model": str(path)}
        if sliced:
            request["gcode"] = str(sliced)
        if not self.working.acquire(blocking=False):
            raise Busy("Another calculation is running. Wait for it or cancel it.")
        try:
            self.cancelled.clear()
            start = time.monotonic()
            self.job = ("Starting", 0.0, start)

            def progress(text, fraction):
                self.job = (text, fraction, start)

            extra = {"keep": self.keep} if route in ("/api/slice", "/api/analyze") else {}
            function = getattr(analysis, _CALCULATIONS[route])
            return function(self.catalog, request, workdir=self.directory, progress=progress,
                            cancelled=self.cancelled.is_set, **extra)
        finally:
            self.job = None
            self._prune()
            self.working.release()

    def _prune(self):
        """Sliced plates are read into memory, so only the newest stay on disk as a cache."""
        runs = self.directory / "slices"
        if runs.is_dir():
            for old in sorted(runs.iterdir(), key=lambda p: p.stat().st_mtime)[:-_SLICES]:
                shutil.rmtree(old, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    timeout = 15
    unread = False

    def finish(self):
        # Closing a socket with unread data resets it on Windows and the client loses the reply.
        if self.unread:
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(1)
                while self.connection.recv(1 << 20):
                    pass
            except OSError:
                pass
        super().finish()

    def log_message(self, *args):
        # Request URLs can contain local file names.
        pass

    def _send(self, status, data, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def _body(self, limit):
        """The request body, or None when an error has already been sent."""
        if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
            self._send(411, {"error": "A single content length is required."})
            return None
        size = int(self.headers["Content-Length"])
        if not 0 < size <= limit:
            self._send(413, {"error": "Empty or oversized request. The file limit is 64 MiB."})
            return None
        body = self.rfile.read(size)
        self.unread = False
        if len(body) != size:
            raise ValueError("Incomplete request.")
        return body

    def _dispatch(self):
        srv = self.server
        post = self.unread = self.command == "POST"
        origins = self.headers.get_all("Origin", [])
        if (self.headers.get_all("Host") != [srv.host]
                or ((post or origins) and origins != [srv.url])
                or self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")):
            return self._send(403, {"error": "Only same-origin requests are allowed."})
        url = urlsplit(self.path)
        route = url.path
        if not post and route in _ASSETS:
            asset = _WEB / ("index.html" if route == "/" else route[1:])
            return self._send(200, asset.read_bytes(), _ASSETS[route])
        query = parse_qs(url.query, max_num_fields=4)
        if post:
            result = self._post(route, query)
        elif route == "/api/progress":
            result = srv.progress()
        elif route == "/api/surface":
            result = srv.surface(query)
        elif route == "/api/toolpaths":
            result = srv.toolpaths(query["study"][0])
        elif route == "/api/catalog":
            result = dict(printers=srv.catalog.printers(), version=srv.catalog.version,
                          preferred=os.getenv("FEM_PRINTER"))
        elif route == "/api/profiles":
            result = _profiles(srv.catalog, query["printer"][0])
        elif route == "/api/demo":
            from .demo import demo_request, demo_stl
            result = srv.upload("demo.stl", demo_stl())
            result["request"] = dict(demo_request(), model=result["model"])
        else:
            return self._send(404, {"error": "Unknown endpoint."})
        if result is not None:
            self._send(200, result)

    def _post(self, route, query):
        """The reply of a POST, or None when an error has already been sent."""
        srv = self.server
        upload = route in ("/api/upload", "/api/gcode")
        if route == "/api/cancel":
            if self.headers.get("Content-Length", "0") != "0" and self._body(1024) is None:
                return None
            self.unread = False
            return srv.cancel()
        if not upload and route not in ("/api/preview", *_CALCULATIONS):
            return self._send(404, {"error": "Unknown endpoint."})
        if not upload and self.headers.get_content_type() != "application/json":
            return self._send(415, {"error": "Expected application/json."})
        body = self._body(_UPLOAD_LIMIT if upload else 512 * 1024)
        if body is None:
            return None
        if route == "/api/upload":
            return srv.upload(query["name"][0], body)
        if route == "/api/gcode":
            return srv.attach(query["name"][0], query["model"][0], body)
        return srv.calculate(route, json.loads(body))

    def do_GET(self):
        try:
            self._dispatch()
        except (ConnectionError, TimeoutError):
            return
        except (Busy, analysis.Cancelled) as exc:
            self._send(409, {"error": str(exc)})
        except (ValueError, RuntimeError, OverflowError) as exc:
            message = str(exc)
            for path in (self.server.directory.resolve(), self.server.directory):
                message = message.replace(str(path), "<session>")
            self._send(400, {"error": message})
        except (KeyError, TypeError, IndexError, RecursionError):
            self._send(400, {"error": "Missing or invalid request fields."})
        except MemoryError:
            self._send(500, {"error": "Not enough memory: use a coarser quality or a larger cell size."})
        except Exception:
            self._send(500, {"error": "Unable to process the request. Check the model and settings."})

    do_POST = do_GET


def launch(catalog):
    with TemporaryDirectory(prefix="3d-print-fem-") as directory, Studio(catalog, directory) as server:
        print(f"Open {server.url} in a browser. Press Ctrl+C to stop.", flush=True)
        webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.cancelled.set()
