# -*- coding: utf-8 -*-
"""
LIVE SOFA scene: the finger of soft_finger_scene.py driven in real time from the web dashboard
(slider, presets, cycles or the MediaPipe hand tracking) through sofa/live_bridge.py.

  With the SOFA GUI (watch both):   runSofa sofa/soft_finger_live_scene.py         then press "Animate"
  Headless (recommended):           python sofa/live_server.py --mesh h2
  In both cases open                http://127.0.0.1:8765/   (Chrome / Edge; allow the camera for hand control)

Environment variables: SOFT_FINGER_MESH (mesh tag), SOFT_FINGER_PORT (default 8765),
SOFT_FINGER_RATE (pressure slew rate, kPa/s, default 1500), SOFT_FINGER_SERIAL (optional serial port).
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np
import Sofa
import Sofa.Core

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import soft_finger_scene as base  # noqa: E402
from live_bridge import LiveBridge, surface_info  # noqa: E402

_BRIDGE = None   # one server per process (runSofa may reload the scene)


CAL = os.path.join(ROOT, "results", "live_calibration.json")
if os.path.exists(CAL):   # real-time defaults: coarse mesh + corotational + locking-corrected modulus
    _c = json.load(open(CAL))
    os.environ.setdefault("SOFT_FINGER_MESH", _c["mesh"])
    os.environ.setdefault("SOFT_FINGER_FEM", _c["fem_model"])
    os.environ.setdefault("SOFT_FINGER_SCALE", str(_c["stiffness_scale"]))
os.environ.setdefault("SOFT_FINGER_SOLVER", "dynamic")      # one linear solve per frame (real time)


def model_curve(tag):
    """theta(p) used for the inverse map of the hand control."""
    if float(os.environ.get("SOFT_FINGER_SCALE", "1")) != 1.0:      # corrected real-time model -> converged reference
        src = os.path.join(ROOT, "results", "q2_reference_curve.csv")
        rows = list(csv.DictReader(l for l in open(src) if not l.startswith("#")))
        rows = [r for r in rows if float(r["pressure_kPa"]) <= 650]
        return dict(p_kPa=[float(r["pressure_kPa"]) for r in rows], theta_deg=[float(r["theta_deg"]) for r in rows],
                    source="converged reference (real-time model is stiffness-corrected)")
    for src, name in ((os.path.join(ROOT, "results", "sofa", tag, "sofa_results.csv"), "SOFA batch run"),
                      (os.path.join(ROOT, "results", "sofa_equiv", tag, "sofa_results.csv"), "quasi-static reference")):
        if os.path.exists(src):
            rows = list(csv.DictReader(l for l in open(src) if not l.startswith("#")))
            p = [0.0] + [float(r["pressure_kPa"]) for r in rows if float(r["pressure_kPa"]) > 0]
            th = [0.0] + [float(r["theta_deg"]) for r in rows if float(r["pressure_kPa"]) > 0]
            return dict(p_kPa=p, theta_deg=th, source=name)
    return None


class LiveController(Sofa.Core.Controller):
    def __init__(self, *args, **kw):
        Sofa.Core.Controller.__init__(self, *args, **kw)
        self.root, self.bridge, self.ids = kw["root"], kw["bridge"], kw["ids"]
        h = base.HANDLES
        self.constraint, self.markers, self.fem_mo, self.params = h["constraint"], h["markers"], h["fem_mo"], h["params"]
        self.rate = float(os.environ.get("SOFT_FINGER_RATE", "1500"))
        self.p = 0.0
        self.m0 = None
        mx = self.params["marker_x"]
        self.ia, self.ib = mx.index(self.params["angle_markers"][0]), mx.index(self.params["angle_markers"][1])
        self.t_wall = time.time(); self.n_steps = 0; self.sim_hz = 0.0; self.t_sim = 0.0

    def onAnimateBeginEvent(self, event):
        if self.m0 is None:
            self.m0 = np.array(self.markers.position.value, dtype=float).copy()
        dt = float(self.root.dt.value)
        tgt = self.bridge.get_target()
        dp = max(-self.rate * dt, min(self.rate * dt, tgt - self.p))
        self.p += dp
        base.HANDLES["set_pressure"](self.p)

    def onAnimateEndEvent(self, event):
        self.n_steps += 1
        self.t_sim += float(self.root.dt.value)
        now = time.time()
        if now - self.t_wall >= 1.0:
            self.sim_hz = self.n_steps / (now - self.t_wall); self.n_steps = 0; self.t_wall = now
        if not self.bridge.wants_frame():
            return
        m = np.array(self.markers.position.value, dtype=float)
        t0 = self.m0[self.ib] - self.m0[self.ia]; t = m[self.ib] - m[self.ia]
        th = math.degrees(math.atan2(t0[2], t0[0]) - math.atan2(t[2], t[0]))
        X = np.array(self.fem_mo.position.value, dtype=float)
        self.bridge.publish(dict(t=self.t_sim, p_kPa=self.p, theta_deg=th, tip=m[-1].tolist(),
                                 sim_hz=self.sim_hz, source="SOFA", pos=X[self.ids]))


def createScene(rootNode):
    global _BRIDGE
    base.createScene(rootNode, batch_controller=False)
    h = base.HANDLES
    cfg, params = h["cfg"], h["params"]
    tag = cfg["mesh_tag"]
    m = np.load(os.path.join(ROOT, "mesh", f"finger_{tag}.npz"))
    mr = h["mat"]["mooney_rivlin"]
    fem = os.environ.get("SOFT_FINGER_FEM", "hyperelastic"); sc = os.environ.get("SOFT_FINGER_SCALE", "1")
    info, ids = surface_info(m["verts"], m["surf"], params, model=f"SOFA live ({tag}, {fem}, E x {float(sc):.3g})",
                             extra=dict(mode="sofa", mesh=tag, curve=model_curve(tag),
                                        material=dict(C10_MPa=mr["C10_MPa"], C01_MPa=mr["C01_MPa"], K_MPa=mr["K_MPa"]),
                                        p_max_kPa=max(cfg["pressures_kPa"]), dt=cfg["dt"]))
    if _BRIDGE is None:
        _BRIDGE = LiveBridge(info, p_max_kPa=max(cfg["pressures_kPa"]), serial_port=os.environ.get("SOFT_FINGER_SERIAL"))
        _BRIDGE.serve(port=int(os.environ.get("SOFT_FINGER_PORT", "8765")))
    else:
        _BRIDGE.info = info
    rootNode.addObject(LiveController(name="liveController", root=rootNode, bridge=_BRIDGE, ids=ids))
    return rootNode
