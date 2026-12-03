"""
One command for the conference paper with REAL SOFA results (run on the computer where SOFA is installed):
    python sofa/run_conference_pipeline.py                 # all three meshes
    python sofa/run_conference_pipeline.py --meshes h2 h2_z0p5
Steps: SOFA batch runs -> post-processing (figS1..3 + results/sofa/sofa_summary.json, with the Q2 reference curve)
       -> dashboard offline model from the SOFA runs -> conference paper rebuilt with the SOFA numbers
(the yellow provisional values of the paper are then replaced by the SOFA values).
"""
import argparse, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--meshes", nargs="+", default=["h2", "h2_z0p5", "h2_z0p5_n3"])
ap.add_argument("--skip-sofa", action="store_true", help="only post-process existing results/sofa/<mesh> runs")
a = ap.parse_args()
py = sys.executable
def run(*cmd):
    print(">>", " ".join(cmd), flush=True); t = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True); print(f"   ({time.time() - t:.0f} s)")
if not a.skip_sofa:
    for m in a.meshes:
        run(py, "sofa/run_sofa_batch.py", "--mesh", m)
run(py, "sofa/postprocess_sofa.py", "--ref-csv", "results/q2_reference_curve.csv")
run(py, "dashboard/build_surrogate.py", "--src", "results/sofa")
run(py, "paper/build_conference_final.py")
print("done: paper/IAAMM3_SoftPLA_Finger_conference_final.docx now uses the SOFA results")
