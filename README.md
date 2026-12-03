# Soft PLA pneumatic finger – SOFA model and real-time digital twin

Code accompanying the IAAMM-3 conference paper
*"Design and Real-Time SOFA Simulation of a Printable Soft PLA Pneumatic Finger with a Vision-Controlled Digital Twin"*
(M. Jahangiri, F. Sardasteh, A. Koochi, M. Goharimanesh – ARCSLAB, University of Torbat Heydarieh).

* parametric, support-free PneuNet finger (8 chambers, 90 × 20 × 18 mm) → printable STL + SOFA meshes
* SOFA scene: static Newton solution per pressure level (0–6 bar), corotational FEM, follower pressure load
* real-time digital twin: SOFA ↔ HTTP/SSE bridge (Python standard library) ↔ web dashboard (three.js, Plotly)
* hand control with MediaPipe: the simulated finger mirrors the flexion of the operator's finger

## Repository layout
| Folder | Content |
|---|---|
| `design/` | parametric geometry generator, `params.json`, STL, OpenSCAD, FreeCAD/STEP script, drawing |
| `tools/make_meshes.py` | generates all tetrahedral meshes into `mesh/` |
| `sofa/` | SOFA scenes, batch runner, post-processing, live server and bridge, diagnostic scene |
| `fe_reference/` | independent Newton solvers (linear tetrahedra and 27-node hexahedra) used as reference |
| `dashboard/` | interactive dashboard (`index.html`), offline-model builder, library fetcher, Arduino sketch |
| `analysis/` | figure scripts |
| `material/`, `results/` | material constants, converged reference curve, live-mode calibration, SOFA result summaries |

## Quick start
```bash
pip install -r requirements.txt
python tools/make_meshes.py                        # meshes h2, h2_z0p5, h2_z0p5_n3, h4
# SOFA batch runs (SOFA v23.12+ with SofaPython3; PYTHONPATH/SOFA_ROOT set)
python sofa/run_sofa_batch.py --mesh h2            # also h2_z0p5, h2_z0p5_n3 (slow)
python sofa/postprocess_sofa.py --ref-csv results/q2_reference_curve.csv
python dashboard/build_surrogate.py --src results/sofa
# real-time digital twin
python sofa/live_server.py                         # then open http://127.0.0.1:8765/
python sofa/live_server.py --surrogate             # without SOFA
```
GUI: `runSofa -l SofaPython3 sofa/soft_finger_scene.py` (batch) or `sofa/soft_finger_live_scene.py` (live).
Without internet access to the CDNs, run `python dashboard/vendor/fetch_libs.py` once on a connected computer.

## Notes
* The SoftRobots `SurfacePressureConstraint` with the dynamic solver, and the load stiffness of the follower pressure
  in the Newton tangent, did not converge for this stiff actuator; the scene therefore uses `SurfacePressureForceField`
  with `useTangentStiffness=False` (option `pressure_model` in `sofa/sim_config.json`).
* Linear tetrahedra lock in the thin walls: the finest SOFA mesh reaches about 68 % of the converged
  quadratic-element bending angle at 6 bar. The live mode uses a coarse mesh with a stiffness correction
  (`results/live_calibration.json`).

## Citation
[[Add the conference reference after publication.]]

## License
MIT (see `LICENSE`).
