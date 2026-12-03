"""Figure: architecture of the real-time SOFA digital twin with vision-based teleoperation."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "serif", "font.size": 7})
fig, ax = plt.subplots(figsize=(6.9, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="0.25", lw=0.7))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.4, weight="bold")
    for k, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.0 - 3.1 * k, l, ha="center", va="top", fontsize=6.2)
def arrow(a, b, txt=None, off=(0, 1.4), rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="0.2", connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], txt, ha="center", fontsize=5.9, style="italic")
box(0.5, 22, 19, 18, "Parametric design", ["params.json", "box-CSG geometry", "STL · tetra meshes", "cavity surface"], "#eef3fb")
box(26, 18, 23, 22, "SOFA + SoftRobots", ["implicit Euler, LDL", "Mooney–Rivlin tetrahedra", "SurfacePressureConstraint", "LiveController", "(slew-rate limited p)"], "#e9f6ef")
box(57, 22, 15.5, 18, "Live bridge", ["Python stdlib", "HTTP + SSE", "no extra", "packages"], "#fdf3e6")
box(81, 18, 18, 22, "Web dashboard", ["three.js 3-D view", "Plotly charts", "θ–p, time history", "CSV recording"], "#f4eefb")
box(81, 1, 18, 12, "MediaPipe", ["hand landmarks", "flexion φ → p*"], "#fbeeee")
box(30, 1, 15, 12, "Regulator", ["optional, serial", "\"P,<kPa>\""], "#f2f2f2")
box(57, 1, 15.5, 12, "Camera", ["webcam", "640 × 480"], "#f2f2f2")
arrow((20.3, 31), (25.6, 31), "meshes")
arrow((49.6, 33), (56.6, 33), "x, θ, p", off=(0, 1.4))
arrow((56.6, 27), (49.6, 27), "p*", off=(0, -3.4))
arrow((73.0, 33), (80.6, 33), "SSE", off=(0, 1.4))
arrow((80.6, 27), (73.0, 27), "POST p*", off=(0, -3.4))
arrow((90, 13.6), (90, 17.6), None)
arrow((73.0, 7), (80.6, 7), "frames", off=(0, 1.4))
arrow((58.5, 21.6), (42, 13.6), "p*", off=(3.5, -2.8), rad=0.0)
fig.savefig(os.path.join(ROOT, "figures", "figC_live_architecture.png"), dpi=400, bbox_inches="tight")
print("ok")
