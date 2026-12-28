"""Loopback-only web interface for one local FEM session."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np

from . import analysis
from .geometry import MESH_EXTENSIONS, load_mesh, voxelize_mesh
from .materials import material_for

_WEB = Path(__file__).with_name("web")
_ASSETS = {"/": "text/html", "/index.html": "text/html", "/app.js": "text/javascript",
           "/viewer.js": "text/javascript", "/style.css": "text/css"}
_ASSETS |= {f"/scene/{p.name}": "text/javascript" for p in (_WEB / "scene").glob("*.js")}
_UPLOAD_LIMIT = 64 * 1024**2
_FIELDS = {"printer", "filament", "process", "fixed", "loaded", "force_n", "target",
           "voxel_mm", "walls", "infill_pct", "layer_resolved"}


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


class Studio(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, catalog, directory):
        self.catalog = catalog
        self.directory = Path(directory)
        self.models = {}
        self.lock = Lock()
        super().__init__(("127.0.0.1", 0), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host

    def upload(self, name, data):
        suffix = Path(name).suffix.lower()
        if suffix not in MESH_EXTENSIONS:
            raise ValueError("Choose an STL, 3MF or STEP (.step, .stp) file.")
        token = secrets.token_urlsafe(24)
        path = self.directory / (token + suffix)
        path.write_bytes(data)
        try:
            xyz = load_mesh(path).reshape(-1, 3)
            low, high = xyz.min(0), xyz.max(0)
            if np.any(high <= low) or not np.isfinite(high - low).all():
                raise ValueError("The part must have positive dimensions along all three axes.")
        except Exception:
            path.unlink(missing_ok=True)
            raise
        # Bound disk usage while allowing several open tabs.
        if len(self.models) >= 8:
            self.models.pop(next(iter(self.models))).unlink(missing_ok=True)
        self.models[token] = path
        return dict(model=token, size=(high - low).tolist(), min=low.tolist(), max=high.tolist())

    def calculate(self, route, params):
        if not isinstance(params, dict):
            raise ValueError("Expected a JSON object.")
        token = params.pop("model", None)
        if not isinstance(token, str) or token not in self.models:
            raise ValueError("Model missing or expired. Upload the part again.")
        model = self.models[token]
        if route == "/api/preview":
            mesh = voxelize_mesh(load_mesh(model), np.eye(3), params["voxel_mm"])
            if not 0 < mesh.mask.sum() <= 100_000:
                raise ValueError("Adjust voxel size to use 1 to 100,000 solid cells.")
            indices = np.argwhere(mesh.mask)
            start = indices.min(axis=0)
            return dict(field=dict(origin=(mesh.origin + start * mesh.spacing).tolist(),
                                   spacing=mesh.spacing.tolist(), cells=(indices - start).tolist()))
        custom = params.pop("custom", None)
        if params.keys() - _FIELDS:
            raise ValueError("Unknown analysis parameter.")
        if route == "/api/compare":
            if (len(params.get("walls", [])) + 1) * (len(params.get("infill_pct", [])) + 1) > 100:
                raise ValueError("Choose fewer wall and infill combinations.")
            run = analysis.compare
        else:
            run = analysis.analyze
        if custom is None:
            return run(self.catalog, model, **params)
        if not isinstance(custom, dict) or not custom:
            raise ValueError("Provide a material JSON object keyed by filament ID.")
        path = self.directory / "material.json"
        try:
            path.write_text(json.dumps(custom, allow_nan=False), encoding="utf-8")
            return run(self.catalog, model, material_file=path, **params)
        finally:
            path.unlink(missing_ok=True)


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
        with srv.lock:
            if post:
                if route not in ("/api/upload", "/api/preview", "/api/compare", "/api/analyze"):
                    return self._send(404, {"error": "Unknown endpoint."})
                upload = route == "/api/upload"
                if not upload and self.headers.get_content_type() != "application/json":
                    return self._send(415, {"error": "Expected application/json."})
                if "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1:
                    return self._send(411, {"error": "A single content length is required."})
                size = int(self.headers["Content-Length"])
                if not 0 < size <= (_UPLOAD_LIMIT if upload else 512 * 1024):
                    return self._send(413, {"error": "Empty or oversized request. Model limit is 64 MiB."})
                body = self.rfile.read(size)
                self.unread = False
                if len(body) != size:
                    raise ValueError("Incomplete request.")
                result = (srv.upload(query["name"][0], body) if upload
                          else srv.calculate(route, json.loads(body)))
            elif route == "/api/catalog":
                result = dict(printers=srv.catalog.printers(), version=srv.catalog.version,
                              preferred=os.getenv("REA_PRINTER"))
            elif route == "/api/profiles":
                result = _profiles(srv.catalog, query["printer"][0])
            elif route == "/api/demo":
                from .demo import demo_stl
                result = srv.upload("demo.stl", demo_stl())
            else:
                return self._send(404, {"error": "Unknown endpoint."})
        self._send(200, result)

    def do_GET(self):
        try:
            self._dispatch()
        except (ConnectionError, TimeoutError):
            return
        except (ValueError, RuntimeError, OverflowError) as exc:
            self._send(400, {"error": str(exc).replace(str(self.server.directory), "<session>")})
        except (KeyError, TypeError, IndexError, RecursionError):
            self._send(400, {"error": "Missing or invalid request fields."})
        except Exception:
            self._send(500, {"error": "Unable to process the request. Check the model and settings."})

    do_POST = do_GET


def launch(catalog):
    with TemporaryDirectory(prefix="rea-fem-") as directory, Studio(catalog, directory) as server:
        print(f"Open {server.url} in a browser. Press Ctrl+C to stop.", flush=True)
        webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
