"""Figure 4 of the conference paper: architecture of the real-time digital twin
(single-column layout, 8 cm wide; coordinates in inches).
    python analysis/draw_live_architecture.py  ->  figures/figC_live_architecture.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "DejaVu Sans"})
W, H = 3.25, 4.6
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
TT, TX, LB = 6.0, 5.0, 4.8

LANES = [("Operator", 3.62, 0.94, "#fbeeee"), ("Browser", 2.42, 1.12, "#f3eefb"),
         ("Server", 1.47, 0.87, "#fdf3e6"), ("SOFA", 0.36, 1.03, "#eaf6ee")]
for lab, y0, h, c in LANES:
    ax.add_patch(Rectangle((0, y0), W, h, fc=c, ec="none"))
    ax.text(0.08, y0 + h / 2, lab, rotation=90, va="center", ha="center", fontsize=TT, weight="bold", color="#555555")


def box(x, y, w, h, title, lines=(), ec="#333333", fc="white", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", weight="bold", fontsize=TT, color=ec)
    for k, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.22 - 0.12 * k, l, ha="center", va="top", fontsize=TX, color="#222222")


def arr(a, b, txt=None, col="#333333", ls="-", off=(0.05, 0.0), ha="left", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6.5, lw=0.9, color=col, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if txt:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], txt, fontsize=LB, color=col, ha=ha,
                va="center", style="italic")


# ---- operator: hand + webcam -> MediaPipe -> map
hx, hy = 2.83, 3.95
ax.add_patch(FancyBboxPatch((hx, hy), 0.24, 0.2, boxstyle="round,pad=0,rounding_size=0.05", fc="#f2c9a0", ec="#8a5a2b", lw=0.6))
for dx, ln in [(0.02, 0.15), (0.075, 0.19), (0.13, 0.17), (0.185, 0.13)]:
    ax.add_patch(FancyBboxPatch((hx + dx, hy + 0.19), 0.035, ln, boxstyle="round,pad=0,rounding_size=0.015", fc="#f2c9a0", ec="#8a5a2b", lw=0.6))
ax.add_patch(FancyBboxPatch((2.83, 3.68), 0.24, 0.16, boxstyle="round,pad=0,rounding_size=0.03", fc="#555555", ec="#222222", lw=0.6))
ax.add_patch(Circle((2.95, 3.76), 0.05, fc="#9fc5e8", ec="#222222", lw=0.5))
ax.text(2.95, 4.42, "hand", ha="center", fontsize=LB)
arr((2.95, 3.93), (2.95, 3.86), None, col="#8a5a2b")
box(1.62, 3.7, 1.1, 0.78, "MediaPipe", ["Hands: 21", "landmarks", "→ flexion φ"], ec="#b03a2e")
box(0.22, 3.7, 1.26, 0.78, "Hand → p*", ["One-Euro filter", "calibration", "p* = Φ⁻¹(s θmax)"], ec="#b03a2e")
arr((2.81, 3.79), (2.74, 3.79), None, col="#b03a2e")
arr((1.6, 4.09), (1.5, 4.09), None, col="#b03a2e")
ax.text(1.55, 4.17, "φ", fontsize=LB, color="#b03a2e", ha="center", style="italic")

# ---- browser
box(0.22, 2.52, 0.92, 0.88, "Controls", ["slider", "presets", "cycle · hand", "CSV export"], ec="#6c3483")
box(1.2, 2.52, 0.92, 0.88, "3-D view", ["three.js", "|u| or σvM", "orbit, zoom"], ec="#6c3483")
box(2.18, 2.52, 0.95, 0.88, "Charts", ["Plotly", "θ–p curve", "time history"], ec="#6c3483")
arr((0.85, 3.68), (0.85, 3.42), "p*", col="#b03a2e")

# ---- server
box(0.22, 1.55, 2.2, 0.7, "Live bridge", ["Python standard library", "POST /api/pressure → p*", "GET /api/stream → SSE ≤ 25 Hz"], ec="#b9770e")
box(2.5, 1.55, 0.63, 0.7, "Regulator", ["serial", "(optional)"], ec="#7f8c8d", fc="#fbfbfb", ls="--")
arr((0.5, 2.5), (0.5, 2.27), "POST", col="#6c3483")
arr((1.55, 2.27), (1.55, 2.5), "SSE", col="#b9770e")
arr((2.43, 1.9), (2.49, 1.9), None, col="#7f8c8d", ls="--")

# ---- SOFA
box(0.22, 0.46, 1.25, 0.82, "LiveController", ["slew-rate limit", "publishes", "x(t), θ, p"], ec="#1e8449")
box(1.55, 0.46, 1.58, 0.82, "Solver (live)", ["EulerImplicit + LDL", "mesh h4 (4,132 nodes)", "E × 0.29 (locking corr.)"], ec="#1e8449")
arr((0.5, 1.53), (0.5, 1.3), "p*", col="#b9770e")
arr((1.15, 1.3), (1.15, 1.53), "x, θ", col="#1e8449")
arr((1.48, 0.87), (1.54, 0.87), None, col="#1e8449")

ax.text(W / 2, 0.2, "Offline: surrogate.js (13 SOFA batch solutions) replaces", ha="center", fontsize=LB, color="#555555")
ax.text(W / 2, 0.08, "the server when the dashboard runs without SOFA.", ha="center", fontsize=LB, color="#555555")
fig.savefig(os.path.join(ROOT, "figures", "figC_live_architecture.png"), dpi=500)
print("ok")
