# -*- coding: utf-8 -*-
"""
Live bridge between a running simulation (SOFA or the offline surrogate) and the web dashboard.
Python standard library only (runs inside SofaPython3 without extra packages).

    HTTP endpoints (default http://127.0.0.1:8765)
      GET  /                 -> dashboard/index.html (and the other static files of dashboard/)
      GET  /api/info         -> mesh for display (rest positions of the surface vertices, triangles), model data
      GET  /api/stream       -> Server-Sent Events, one JSON frame per published simulation state
      GET  /api/state        -> last frame (JSON)
      POST /api/pressure     -> {"p_kPa": 250}            set the target cavity pressure
      POST /api/reset        -> {}                         target 0 and clear the history

    Frame: {"seq", "t", "p_kPa", "p_target_kPa", "theta_deg", "tip": [x, y, z], "sim_hz", "pos": <base64 float32 xyz>}

Optional hardware output (--serial PORT): every target pressure is also written as "P,<kPa>\\n" to a serial
port (requires pyserial), e.g. to an Arduino that drives a proportional pressure regulator.
"""
import base64
import json
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DASH = os.path.join(ROOT, "dashboard")


def b64_f32(arr):
    """numpy array (any shape) -> base64 string of little-endian float32"""
    import numpy as np
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


class LiveBridge:
    def __init__(self, info, p_max_kPa=600.0, max_hz=25.0, serial_port=None, log=print):
        self.info = info                      # dict returned by /api/info
        self.p_max = float(p_max_kPa)
        self.min_dt = 1.0 / max_hz
        self.lock = threading.Condition()
        self.target = 0.0
        self.frame = None
        self.seq = 0
        self._last_pub = 0.0
        self.log = log
        self.clients = 0
        self.serial = None
        if serial_port:
            try:
                import serial  # pyserial
                self.serial = serial.Serial(serial_port, 115200, timeout=0)
                log(f"[bridge] serial output on {serial_port}")
            except Exception as e:  # pragma: no cover
                log(f"[bridge] serial port not available ({e}); continuing without hardware output")

    # ---------------------------------------------------------------- simulation side
    def get_target(self):
        with self.lock:
            return self.target

    def set_target(self, p):
        p = max(0.0, min(self.p_max, float(p)))
        with self.lock:
            self.target = p
        if self.serial is not None:
            try:
                self.serial.write(f"P,{p:.1f}\n".encode())
            except Exception:
                pass
        return p

    def wants_frame(self):
        return time.time() - self._last_pub >= self.min_dt

    def publish(self, frame):
        """frame: dict (see module doc); 'pos' may be a numpy array (converted to base64 float32)"""
        if "pos" in frame and not isinstance(frame["pos"], str):
            frame["pos"] = b64_f32(frame["pos"])
        with self.lock:
            self.seq += 1
            frame["seq"] = self.seq
            frame["p_target_kPa"] = self.target
            self.frame = frame
            self._last_pub = time.time()
            self.lock.notify_all()

    # ---------------------------------------------------------------- server side
    def serve(self, host="127.0.0.1", port=8765):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                b = body if isinstance(body, bytes) else body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(b)

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                path = urlparse(self.path).path
                if path == "/api/info":
                    return self._send(200, json.dumps(bridge.info))
                if path == "/api/state":
                    with bridge.lock:
                        f = bridge.frame
                    return self._send(200, json.dumps(f or {}))
                if path == "/api/stream":
                    return self._stream()
                # static files of the dashboard
                rel = "index.html" if path in ("/", "") else path.lstrip("/")
                full = os.path.normpath(os.path.join(DASH, rel))
                if not full.startswith(DASH) or not os.path.isfile(full):
                    return self._send(404, "not found", "text/plain")
                ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
                if full.endswith(".js") or full.endswith(".mjs"):
                    ctype = "text/javascript"
                if full.endswith(".wasm"):
                    ctype = "application/wasm"
                with open(full, "rb") as fh:
                    return self._send(200, fh.read(), ctype)

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                last = -1
                bridge.clients += 1
                try:
                    while True:
                        with bridge.lock:
                            bridge.lock.wait_for(lambda: bridge.frame is not None and bridge.seq != last, timeout=2.0)
                            f, s = bridge.frame, bridge.seq
                        if f is None or s == last:
                            self.wfile.write(b": keep-alive\n\n"); self.wfile.flush(); continue
                        last = s
                        self.wfile.write(b"data: " + json.dumps(f).encode() + b"\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    bridge.clients -= 1

            def do_POST(self):
                path = urlparse(self.path).path
                n = int(self.headers.get("Content-Length", 0) or 0)
                try:
                    data = json.loads(self.rfile.read(n) or b"{}")
                except Exception:
                    return self._send(400, '{"error":"bad json"}')
                if path == "/api/pressure":
                    p = bridge.set_target(data.get("p_kPa", 0.0))
                    return self._send(200, json.dumps({"p_target_kPa": p}))
                if path == "/api/reset":
                    bridge.set_target(0.0)
                    return self._send(200, '{"ok":true}')
                return self._send(404, '{"error":"unknown endpoint"}')

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):   # silence disconnects of closed browser tabs
                import sys
                if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
                    return
                super().handle_error(request, client_address)

        srv = Server((host, port), Handler)
        srv.daemon_threads = True
        th = threading.Thread(target=srv.serve_forever, name="soft-finger-bridge", daemon=True)
        th.start()
        self.log(f"[bridge] dashboard: http://{host}:{port}/   (stream: /api/stream)")
        return srv


def surface_info(verts, surf_tris, params, model, extra=None):
    """Display mesh = surface vertices only (re-indexed). Returns (info dict, surface vertex ids)."""
    import numpy as np
    ids, inv = np.unique(surf_tris.ravel(), return_inverse=True)
    tris = inv.reshape(-1, 3)
    info = dict(model=model, n_vertices=int(len(ids)), n_triangles=int(len(tris)),
                rest=b64_f32(verts[ids]), tris=base64.b64encode(np.ascontiguousarray(tris, dtype="<u4").tobytes()).decode(),
                params=dict(length=float(verts[:, 0].max()), width=params["width_W"], height=params["total_height_H"],
                            clamp=params["clamp_length"]))
    if extra:
        info.update(extra)
    return info, ids
