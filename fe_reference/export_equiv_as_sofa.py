"""
Write the quasi-static reference solution of the SOFA discrete model (fe_solver.py: same tetrahedral mesh, same
Mooney-Rivlin law, same follower pressure, clamp and markers; half model + symmetry) in the SOFA output format
    results/sofa_equiv/<tag>/sofa_results.csv  +  positions/positions_p<p>kPa.txt  (FULL mesh node order)
so that sofa/postprocess_sofa.py can treat it exactly like a SOFA run:
    python fe_reference/export_equiv_as_sofa.py h2 h2_z0p5 h2_z0p5_n3
    python sofa/postprocess_sofa.py --src results/sofa_equiv --prefix figE --label "SOFA model (quasi-static reference)"
These are NOT SOFA results; they are the converged static equilibrium of the same discrete model, used to
check the SOFA runs and as provisional values until SOFA has been run.
"""
import os, sys, shutil
import numpy as np
from scipy.spatial import cKDTree
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def export(tag):
    fr = os.path.join(ROOT, "results", f"t4_equiv_{tag}_fields.npz")
    if not os.path.exists(fr):
        print("missing", fr); return
    F = np.load(fr); Xh, ph, xh = F["X"], F["p"], F["x"]
    if ph.max() < 10:            # stored in MPa
        ph = np.round(ph * 1e3, 6)
    full = np.load(os.path.join(ROOT, "mesh", f"finger_{tag}.npz"))["verts"]
    q = full.copy(); q[:, 1] = np.abs(q[:, 1])
    d, idx = cKDTree(Xh).query(q)
    assert d.max() < 1e-6, f"half/full meshes do not match ({d.max()})"
    neg = full[:, 1] < 0
    out = os.path.join(ROOT, "results", "sofa_equiv", tag); os.makedirs(os.path.join(out, "positions"), exist_ok=True)
    for p, x in zip(np.r_[0.0, ph], [Xh] + list(xh)):
        u = x - Xh
        uf = u[idx]; uf[neg, 1] *= -1
        np.savetxt(os.path.join(out, "positions", f"positions_p{p:g}kPa.txt"), full + uf, fmt="%.6f")
    src = os.path.join(ROOT, "results", f"t4_equiv_{tag}.csv")
    lines = [l for l in open(src) if not l.startswith("#")]
    hdr = lines[0].strip().split(",")
    zero = ",".join("0" if h not in ("theta_deg", "tip_dx_mm", "tip_dz_mm", "eps_max_log") else "0" for h in hdr)
    with open(os.path.join(out, "sofa_results.csv"), "w") as f:
        f.write(f"# quasi-static reference solution of the SOFA discrete model (fe_solver.py), mesh {tag} - NOT a SOFA run\n")
        f.write(lines[0]); f.write(zero + "\n"); f.writelines(lines[1:])
    print("wrote", out, len(ph) + 1, "levels")


if __name__ == "__main__":
    for t in (sys.argv[1:] or ["h2", "h2_z0p5", "h2_z0p5_n3"]):
        export(t)
