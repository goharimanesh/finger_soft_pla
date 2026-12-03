"""SOFA scene graph of the finger model (conference paper figure)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "serif", "font.size": 6.2})
fig, ax = plt.subplots(figsize=(3.45, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 10.6); ax.axis("off")
def node(x, y, title, comps, w=4.4, fc="#eef3fa"):
    h = 0.42 + 0.33 * len(comps)
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec="k", lw=0.7))
    ax.text(x + 0.12, y - 0.25, title, weight="bold", fontsize=6.6, va="center")
    for k, c in enumerate(comps):
        ax.text(x + 0.25, y - 0.6 - 0.33 * k, c, va="center", family="monospace", fontsize=5.4)
    return (x, y, w, h)
def link(a, b):
    ax.annotate("", xy=(b[0], b[1] - 0.2), xytext=(a[0] + 0.3, a[1] - a[3]), arrowprops=dict(arrowstyle="-|>", lw=0.6,
                connectionstyle="angle,angleA=-90,angleB=180,rad=0"))
r = node(0.1, 10.5, "root", ["DefaultAnimationLoop", "PressureController (Python)"], w=5.6, fc="#f5f5f5")
f = node(1.0, 8.9, "finger", ["StaticSolver (Newton) + SparseLDLSolver", "MeshVTKLoader → TetrahedronSetTopology",
                              "MechanicalObject (Vec3)", "UniformMass", "TetrahedronFEMForceField",
                              "   method = large (corotational)", "BoxROI + FixedConstraint (clamp)",
                              "(live: EulerImplicitSolver)"], w=7.7)
c = node(2.0, 5.55, "cavity", ["MeshOBJLoader / MeshTopology", "MechanicalObject",
                               "SurfacePressureForceField (p, kPa)", "BarycentricMapping"], w=7.5, fc="#fdecea")
m = node(2.0, 3.2, "markers", ["MechanicalObject (x = 82, 90 mm)", "BarycentricMapping"], w=7.5, fc="#eaf6ee")
v = node(2.0, 1.55, "visual", ["OglModel + BarycentricMapping"], w=7.5, fc="#fff8e1")
for a, b in ((r, f), (f, c), (f, m), (f, v)):
    link(a, b)
fig.savefig(os.path.join(ROOT, "figures", "figS0_sofa_scene_graph.png"), dpi=400, bbox_inches="tight")
print("ok")
