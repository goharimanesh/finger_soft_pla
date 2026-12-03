"""Generate all meshes used by the SOFA scenes (they are not stored in the repository).
    python tools/make_meshes.py            # h2, h2_z0p5, h2_z0p5_n3 (paper) and h4 (live dashboard)
"""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [["--h", "2"], ["--h", "2", "--hz", "0.5"], ["--h", "2", "--hz", "0.5", "--nthin", "3"],
        ["--h", "4", "--nthin", "1", "--tag", "h4"]]
for i, args in enumerate(RUNS):
    cmd = [sys.executable, "design/generate_geometry.py"] + args + ([] if i == 0 else ["--no-print-stl"])
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
print("meshes written to mesh/")
