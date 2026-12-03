# Soft PLA finger – interactive digital twin

| File | Purpose |
|---|---|
| `index.html` | Dashboard (three.js 3-D view, Plotly charts, MediaPipe hand control, CSV recording) |
| `data/surrogate.js` | Precomputed model for offline use (`python dashboard/build_surrogate.py`) |
| `vendor/fetch_libs.py` | Downloads three.js, Plotly, MediaPipe and the hand model for use without internet |
| `hardware/pressure_regulator.ino` | Optional: drive a proportional pressure regulator from the bridge |
| `../sofa/live_server.py` | Real-time SOFA server (or `--surrogate` without SOFA) |
| `../sofa/live_bridge.py` | HTTP + Server-Sent-Events bridge (standard library only) |
| `../sofa/soft_finger_live_scene.py` | Live scene for `runSofa` (GUI and dashboard at the same time) |

## Run
```bash
python sofa/live_server.py --mesh h2          # SOFA (SofaPython3 + SoftRobots) – real time
python sofa/live_server.py --surrogate        # no SOFA – replays the precomputed model
# then open http://127.0.0.1:8765/  in Chrome or Edge
```
Or with the SOFA GUI: `runSofa sofa/soft_finger_live_scene.py` (press Animate) and open the same address.
Opening `index.html` directly (file://) works in offline mode, but the camera needs http://localhost.

## Hand control
*Command by → Hand*, allow the camera, show one hand. The flexion of the index (or middle) finger
φ = MCP + PIP + DIP angle (3-D world landmarks of MediaPipe Hands) is filtered with a One-Euro filter,
normalised with the *open*/*closed* calibration and mapped either
* **Mirror angle**: θ_target = s·θ(p_max) → p = θ⁻¹(θ_target) using the model curve, or
* **Flexion → pressure**: p = s·p_max.

Server API: `GET /api/info`, `GET /api/stream` (SSE), `GET /api/state`, `POST /api/pressure {"p_kPa":…}`, `POST /api/reset`.
