# -*- coding: utf-8 -*-
"""
Headless (no GUI) execution of the SOFA finger scene.

    cd <project root>
    python sofa/run_sofa_batch.py                    # mesh from sofa/sim_config.json
    python sofa/run_sofa_batch.py --mesh h2          # mesh study: h2, h2_z0p5, h2_z0p5_n3
    Output: results/sofa/<mesh>/sofa_results.csv and positions/positions_p<p>kPa.txt

Requires SofaPython3 on PYTHONPATH (e.g. <SOFA>/plugins/SofaPython3/lib/python3/site-packages) and the
SoftRobots plugin (set SOFA_ROOT or load it through plugin_list.conf).
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import Sofa  # noqa: E402
import Sofa.Core  # noqa: E402
import Sofa.Simulation  # noqa: E402

try:
    import SofaRuntime  # noqa: F401  (older SofaPython3 releases)
except ImportError:
    pass

import soft_finger_scene  # noqa: E402


def main(max_steps=200000):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default=None, help="mesh tag (h2, h2_z0p5, h2_z0p5_n3); default from sim_config.json")
    a = ap.parse_args()
    if a.mesh:
        os.environ["SOFT_FINGER_MESH"] = a.mesh
    root = Sofa.Core.Node("root")
    soft_finger_scene.createScene(root)
    if hasattr(Sofa.Simulation, "initRoot"):
        Sofa.Simulation.initRoot(root)
    else:
        Sofa.Simulation.init(root)
    ctrl = root.getObject("pressureController")
    t0 = time.time()
    n = 0
    while not ctrl.done and n < max_steps:
        Sofa.Simulation.animate(root, root.dt.value)
        n += 1
    print(f"finished: {n} time steps, {time.time() - t0:.1f} s wall time")
    if not ctrl.done:
        ctrl.write_csv()
        print("WARNING: max_steps reached before the last pressure level settled")


if __name__ == "__main__":
    main()
