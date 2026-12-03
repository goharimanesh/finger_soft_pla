"""Figure 2 of the conference paper: SOFA scene graph (single-column layout, 8 cm wide; coordinates in inches).
    python analysis/draw_sofa_scene_graph.py  ->  figures/figS0_sofa_scene_graph.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "DejaVu Sans"})
CAT = {"solver": ("#1f5fa8", "solver"), "topo": ("#6b6b6b", "topology/state"), "mech": ("#b03a2e", "mechanics/load"),
       "bc": ("#7d3c98", "boundary cond."), "map": ("#1e8449", "mapping"), "ctrl": ("#b9770e", "Python")}
W, H = 3.25, 4.75
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
NAME, NOTE, TITLE = 5.6, 4.7, 6.6


def card(x, y, w, h, title, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.8))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.17), w, 0.17, boxstyle="round,pad=0,rounding_size=0.05", fc=ec, ec=ec, lw=0.8))
    ax.text(x + 0.06, y + h - 0.085, title, color="white", weight="bold", fontsize=TITLE, va="center")
    if sub:
        ax.text(x + w - 0.05, y + h - 0.085, sub, color="white", fontsize=NOTE, va="center", ha="right", style="italic")


def comp(x, y, name, cat, note=None):
    col = CAT[cat][0]
    ax.add_patch(FancyBboxPatch((x, y - 0.045), 0.03, 0.09, boxstyle="square,pad=0", fc=col, ec=col))
    ax.text(x + 0.06, y, name, fontsize=NAME, va="center", family="DejaVu Sans Mono")
    if note:
        ax.text(x + 0.06, y - 0.095, note, fontsize=NOTE, va="center", color="#444444", style="italic")


def arrow(a, b, txt=None, col="#333333", style="-|>", off=(0.0, 0.0), ha="left"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=6, lw=0.8, color=col, shrinkA=0, shrinkB=0))
    if txt:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], txt, fontsize=NOTE, color=col, ha=ha,
                va="center", style="italic")


# root
card(0.04, 4.17, 3.17, 0.54, "root", "units mm, kg, s → kPa", "#f4f4f4", "#4d4d4d")
comp(0.1, 4.36, "DefaultAnimationLoop", "solver")
comp(1.62, 4.36, "PressureController", "ctrl", "p = 0…600 kPa → θ, x, ΔV (CSV)")
arrow((1.62, 4.17), (1.62, 4.03), None, col="#999999", style="-")

# finger
card(0.04, 2.36, 3.17, 1.67, "finger", "deformable solid, linear tetrahedra", "#eef4fb", "#1f5fa8")
L = [("StaticSolver", "solver", "Newton per level (paper)"), ("EulerImplicitSolver", "solver", "1 solve per step (live)"),
     ("SparseLDLSolver", "solver", "direct sparse solver"), ("MeshVTKLoader", "topo", "finger_<mesh>.vtk")]
R = [("TetrahedronSetTopology", "topo", "15 k – 64 k nodes"), ("MechanicalObject", "topo", "positions x"),
     ("TetrahedronFEMForceField", "mech", "corotational, E = 249 MPa"), ("UniformMass", "mech", None),
     ("BoxROI+FixedConstraint", "bc", "clamp x ≤ 10 mm")]
for k, (n, c, t) in enumerate(L):
    comp(0.1, 3.73 - 0.31 * k, n, c, t)
yy = 3.73
for n, c, t in R:
    comp(1.62, yy, n, c, t); yy -= 0.31 if t else 0.21

# children (tree spine on the left: every child is attached to the finger node)
card(0.16, 1.25, 3.05, 0.82, "cavity", "pneumatic load", "#fbeeec", "#b03a2e")
comp(0.22, 1.75, "MeshOBJLoader", "topo", "cavity_<mesh>.obj")
comp(0.22, 1.44, "MechanicalObject", "topo")
comp(1.66, 1.75, "SurfacePressureForceField", "mech", "follower load p")
comp(1.66, 1.44, "BarycentricMapping", "map")
card(0.16, 0.33, 1.48, 0.76, "markers", None, "#edf7f0", "#1e8449")
comp(0.22, 0.8, "MechanicalObject", "topo", "s = 82, 90 mm → θ")
comp(0.22, 0.47, "BarycentricMapping", "map")
card(1.73, 0.33, 1.48, 0.76, "visual", None, "#fdf8e8", "#b7950b")
comp(1.79, 0.8, "OglModel", "topo", "surface_<mesh>.obj")
comp(1.79, 0.47, "BarycentricMapping", "map")
ax.plot([0.08, 0.08], [2.36, 0.85], color="#999999", lw=0.8)
for y in (1.66, 0.85):
    ax.plot([0.08, 0.16], [y, y], color="#999999", lw=0.8)
ax.plot([1.69, 1.69], [1.18, 1.25], color="#999999", lw=0) 
ax.plot([0.08, 1.69, 1.69], [1.17, 1.17, 1.09], color="#999999", lw=0.8)
ax.text(0.98, 1.2, "", fontsize=NOTE)
# data flow through the cavity mapping
arrow((0.6, 2.07), (0.6, 2.36), "forces", col="#b03a2e", off=(0.04, 0))
arrow((1.35, 2.36), (1.35, 2.07), "positions", col="#1f5fa8", off=(0.04, 0))
ax.text(2.35, 2.215, "barycentric mapping", fontsize=NOTE, style="italic", color="#555555", ha="center", va="center")

# legend
for key, (lx, ly) in zip(CAT, [(0.08, 0.2), (0.62, 0.2), (1.45, 0.2), (2.35, 0.2), (0.08, 0.07), (0.62, 0.07)]):
    col, lab = CAT[key]
    ax.add_patch(FancyBboxPatch((lx, ly - 0.035), 0.03, 0.07, boxstyle="square,pad=0", fc=col, ec=col))
    ax.text(lx + 0.06, ly, lab, fontsize=NOTE, va="center")
fig.savefig(os.path.join(ROOT, "figures", "figS0_sofa_scene_graph.png"), dpi=500)
print("ok")
