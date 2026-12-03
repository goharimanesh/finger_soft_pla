# -*- coding: utf-8 -*-
"""
Real-time SOFA server for the interactive dashboard (headless).

    python sofa/live_server.py                           # SOFA + SoftRobots required; real-time mesh h4
    python sofa/live_server.py --mesh h2_z0p5 --port 8765 --rate 1500 --realtime 1
    python sofa/live_server.py --surrogate               # NO SOFA: replays the precomputed model (for testing the UI)

then open http://127.0.0.1:8765/  (Chrome or Edge). The dashboard sends the target pressure (slider / presets /
MediaPipe hand tracking); SOFA integrates the finger and streams the deformed surface back.

  --realtime 1   : simulation time is paced to wall-clock time (if SOFA is faster than real time)
  --realtime 0   : as fast as possible
  --serial COM3  : also send the target pressure to a pressure regulator (Arduino sketch in dashboard/hardware/)
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def run_sofa(a):
    os.environ["SOFT_FINGER_MESH"] = a.mesh
    if a.fem:
        os.environ["SOFT_FINGER_FEM"] = a.fem
    if a.scale is not None:
        os.environ["SOFT_FINGER_SCALE"] = str(a.scale)
    os.environ["SOFT_FINGER_PORT"] = str(a.port)
    os.environ["SOFT_FINGER_RATE"] = str(a.rate)
    if a.serial:
        os.environ["SOFT_FINGER_SERIAL"] = a.serial
    import Sofa
    import Sofa.Core
    import Sofa.Simulation
    try:
        import SofaRuntime  # noqa: F401
    except ImportError:
        pass
    import soft_finger_live_scene as live
    root = Sofa.Core.Node("root")
    live.createScene(root)
    (Sofa.Simulation.initRoot if hasattr(Sofa.Simulation, "initRoot") else Sofa.Simulation.init)(root)
    dt = float(root.dt.value)
    print(f"[live] SOFA running, mesh {a.mesh}, dt = {dt} s  - Ctrl+C to stop")
    t0 = time.time(); ts = 0.0
    try:
        while True:
            Sofa.Simulation.animate(root, dt)
            ts += dt
            if a.realtime:
                lag = ts - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
    except KeyboardInterrupt:
        print("\n[live] stopped")


def run_surrogate(a):
    """Replays the precomputed quasi-static fields (dashboard/data/surrogate.js) with a first-order lag,
    so that the full chain dashboard <-> bridge can be tested without SOFA. Clearly labelled as 'surrogate'."""
    import json, re, base64
    import numpy as np
    from live_bridge import LiveBridge
    txt = open(os.path.join(ROOT, "dashboard", "data", "surrogate.js"), encoding="utf-8").read()
    S = json.loads(re.search(r"=\s*(\{.*\})\s*;?\s*$", txt, re.S).group(1))
    f32 = lambda s: np.frombuffer(base64.b64decode(s), dtype="<f4")
    rest = f32(S["rest"]).reshape(-1, 3)
    levels = np.array(S["levels_kPa"], float)
    U = [np.frombuffer(base64.b64decode(u), dtype="<i2").astype(np.float32).reshape(-1, 3) * S["u_scale"] for u in S["u"]]
    info = {k: S[k] for k in ("n_vertices", "n_triangles", "rest", "tris", "params", "curve")}
    info.update(model="surrogate replay (no SOFA)", mode="surrogate-server", p_max_kPa=float(levels[-1]))
    br = LiveBridge(info, p_max_kPa=levels[-1])
    br.serve(port=a.port)
    p, t, tau, dt = 0.0, 0.0, 0.08, 0.02
    th_curve = np.array(S["curve"]["theta_deg"]); p_curve = np.array(S["curve"]["p_kPa"])
    print("[live] SURROGATE replay (no SOFA) - Ctrl+C to stop")
    try:
        while True:
            tgt = br.get_target()
            p += (tgt - p) * (1 - np.exp(-dt / tau)); t += dt
            k = int(np.clip(np.searchsorted(levels, p) - 1, 0, len(levels) - 2)); w = (p - levels[k]) / (levels[k + 1] - levels[k])
            x = rest + (1 - w) * U[k] + w * U[k + 1]
            br.publish(dict(t=t, p_kPa=p, theta_deg=float(np.interp(p, p_curve, th_curve)), tip=[0, 0, 0],
                            sim_hz=1 / dt, source="surrogate", pos=x))
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\n[live] stopped")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="h4", help="h4 = real-time mesh (default); h2, h2_z0p5 are slower")
    ap.add_argument("--fem", default=None, help="corotational (default for live, fast) or hyperelastic")
    ap.add_argument("--scale", type=float, default=None, help="stiffness scale (default from results/live_calibration.json)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--rate", type=float, default=1500.0, help="pressure slew rate (kPa/s)")
    ap.add_argument("--realtime", type=int, default=1)
    ap.add_argument("--serial", default=None)
    ap.add_argument("--surrogate", action="store_true", help="run without SOFA (precomputed model)")
    a = ap.parse_args()
    run_surrogate(a) if a.surrogate else run_sofa(a)
