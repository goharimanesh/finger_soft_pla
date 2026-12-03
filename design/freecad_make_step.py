# FreeCAD macro: builds the Soft PLA finger as a solid and exports STEP + STL.
# Run in FreeCAD: Macro > Macros... > (select this file) > Execute
#   or from a terminal:  FreeCADCmd design/freecad_make_step.py
# Parameters are read from design/params.json so the STEP matches the STL / meshes exactly.
import json
import os

import FreeCAD as App
import Part
import Mesh

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
p = json.load(open(os.path.join(HERE, "params.json")))
W, H, tb, t = p["width_W"], p["total_height_H"], p["base_thickness"], p["wall_thickness_t"]
N, lc, g, Lr = p["n_chambers"], p["chamber_length_lc"], p["chamber_gap_g"], p["root_length"]
cw, chh = p["channel_width"], p["channel_height"]
L = Lr + N * lc + (N - 1) * g
x0 = [Lr + i * (lc + g) for i in range(N)]


def box(x, y, z, lx, ly, lz):
    return Part.makeBox(lx, ly, lz, App.Vector(x, y, z))


solid = box(0, -W / 2, 0, L, W, tb).fuse(box(0, -W / 2, 0, Lr, W, H))
for i in range(N):
    solid = solid.fuse(box(x0[i], -W / 2, 0, lc, W, H))
    if i < N - 1:
        solid = solid.fuse(box(x0[i] + lc, -cw / 2 - t, 0, g, cw + 2 * t, tb + chh + t))
for i in range(N):
    solid = solid.cut(box(x0[i] + t, -W / 2 + t, tb, lc - 2 * t, W - 2 * t, H - t - tb))
solid = solid.cut(box(-0.01, -cw / 2, tb, x0[-1] + t + 0.01, cw, chh))
solid = solid.removeSplitter()

doc = App.newDocument("SoftFinger")
obj = doc.addObject("Part::Feature", "SoftFinger")
obj.Shape = solid
doc.recompute()
solid.exportStep(os.path.join(HERE, "soft_finger.step"))
Mesh.export([obj], os.path.join(HERE, "soft_finger_freecad.stl"))
doc.saveAs(os.path.join(HERE, "soft_finger.FCStd"))
print("volume = %.3f mm^3 (expected 17167.296)" % solid.Volume)
