# -*- coding: utf-8 -*-
"""
DIAGNOSTIC scene: purely static SOFA solution of the finger (no constraint solver, no dynamics).
  - DefaultAnimationLoop + StaticSolver (Newton) + SparseLDLSolver
  - pressure applied as a follower load with SurfacePressureForceField on the cavity surface
  - same mesh, material, clamp and markers as soft_finger_scene.py
Each Animate step solves one pressure increment of 10 kPa (up to 600 kPa); theta is printed at selected levels.
Set DIAG_TANGENT=0 to switch off the load stiffness of the pressure.

    runSofa -l SofaPython3 sofa\\diag_static_scene.py        (press Animate, watch the console)
Expected from the reference solver on mesh h2: about 0.3 deg at 10 kPa, 1.5 deg at 50 kPa, 17.5 deg at 600 kPa.
"""
import math
import os
import sys

import numpy as np
import Sofa
import Sofa.Core

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import soft_finger_scene as base  # noqa: E402

LEVELS = [10.0 * k for k in range(1, 61)]                 # 10 kPa increments up to 600 kPa
REPORT = {10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0}
TANGENT = os.environ.get("DIAG_TANGENT", "1") != "0"     # load stiffness of the follower pressure
FLIP = os.environ.get("DIAG_FLIP", "0") == "1"            # flip cavity normals and pressure sign (same load, opposite tangent sign)
SIGN = -1.0 if FLIP else 1.0


class StaticController(Sofa.Core.Controller):
    def __init__(self, *a, **kw):
        Sofa.Core.Controller.__init__(self, *a, **kw)
        self.ff, self.markers, self.cav, self.solver = kw["ff"], kw["markers"], kw["cav"], kw["solver"]
        self.params = kw["params"]
        mx = self.params["marker_x"]
        self.ia, self.ib = mx.index(self.params["angle_markers"][0]), mx.index(self.params["angle_markers"][1])
        self.k = 0; self.m0 = None; self.V0 = None

    def vol(self):
        X = np.array(self.cav.position.value, dtype=float)
        T = np.array(self.tris, dtype=int)
        a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def onAnimateBeginEvent(self, e):
        if self.m0 is None:
            self.m0 = np.array(self.markers.position.value, dtype=float).copy()
            self.tris = self.kwtris
            self.V0 = self.vol()
        if self.k < len(LEVELS):
            self.ff.pressure.value = SIGN * LEVELS[self.k]

    def onAnimateEndEvent(self, e):
        if self.k >= len(LEVELS):
            return
        m = np.array(self.markers.position.value, dtype=float)
        t0 = self.m0[self.ib] - self.m0[self.ia]; t = m[self.ib] - m[self.ia]
        th = math.degrees(math.atan2(t0[2], t0[0]) - math.atan2(t[2], t[0]))
        dV = 100 * (self.vol() / self.V0 - 1)
        if self.k == 2:
            self.solver.printLog.value = False          # Newton log only for the first two levels
        if LEVELS[self.k] in REPORT:
            print(f"[diag-static] p = {LEVELS[self.k]:6.1f} kPa   theta = {th:8.3f} deg   tip dz = {m[-1][2] - self.m0[-1][2]:8.3f} mm"
                  f"   cavity dV = {dV:+.3f} %", flush=True)
        self.k += 1
        if self.k == len(LEVELS):
            print("[diag-static] done - send these lines", flush=True)


def createScene(root):
    cfg, params, mat = base.load_config()
    tag = cfg["mesh_tag"]
    mr = mat["mooney_rivlin"]
    vol, marker_pts = base.mesh_volume_and_markers(tag, params)
    root.addObject("RequiredPlugin", pluginName=[
        "Sofa.Component.AnimationLoop", "Sofa.Component.Engine.Select", "Sofa.Component.IO.Mesh",
        "Sofa.Component.LinearSolver.Direct", "Sofa.Component.Mapping.Linear", "Sofa.Component.Mass",
        "Sofa.Component.ODESolver.Backward", "Sofa.Component.SolidMechanics.FEM.Elastic",
        "Sofa.Component.SolidMechanics.FEM.HyperElastic", "Sofa.Component.SolidMechanics.Spring",
        "Sofa.Component.StateContainer", "Sofa.Component.Topology.Container.Constant",
        "Sofa.Component.Topology.Container.Dynamic", "Sofa.Component.MechanicalLoad", "Sofa.Component.Visual",
        "Sofa.GL.Component.Rendering3D"])
    root.addObject("VisualStyle", displayFlags="showVisualModels showBehaviorModels")
    root.gravity = [0, 0, 0]
    root.dt = 1.0
    root.addObject("DefaultAnimationLoop")
    f = root.addChild("finger")
    solver = f.addObject("StaticSolver", newton_iterations=40, absolute_correction_tolerance_threshold=1e-6,
                         relative_correction_tolerance_threshold=1e-6, absolute_residual_tolerance_threshold=1e-6,
                         printLog=True)
    f.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
    f.addObject("MeshVTKLoader", name="loader", filename=base.P("mesh", f"finger_{tag}.vtk"))
    f.addObject("TetrahedronSetTopologyContainer", name="container", src="@loader")
    f.addObject("TetrahedronSetTopologyModifier")
    f.addObject("MechanicalObject", name="tetras", template="Vec3")
    f.addObject("TetrahedronSetGeometryAlgorithms", template="Vec3")
    f.addObject("UniformMass", totalMass=mat.get("density_kg_per_mm3", 1.24e-6) * vol)
    fem = os.environ.get("SOFT_FINGER_FEM", "corotational")
    mu0 = 1e3 * mat["mu0_MPa"]; nu = mat.get("nu0", 0.45)
    if fem == "corotational":
        f.addObject("TetrahedronFEMForceField", template="Vec3", method="large",
                    youngModulus=2 * mu0 * (1 + nu), poissonRatio=nu)
    else:
        f.addObject("TetrahedronHyperelasticityFEMForceField", template="Vec3", materialName="MooneyRivlin",
                    ParameterSet=f"{1e3 * mr['C01_MPa']} {1e3 * mr['C10_MPa']} {1e3 * mr['K_MPa']}")
    print(f"[diag-static] mesh {tag}, FEM = {fem}, E = {2 * mu0 * (1 + nu):.0f} kPa", flush=True)
    c = params["clamp_length"]
    f.addObject("BoxROI", name="clampROI", box=[-1, -params["width_W"], -1, c + 1e-3, params["width_W"],
                                                 params["total_height_H"] + 1], drawBoxes=True)
    f.addObject("FixedConstraint", indices="@clampROI.indices")

    cav = f.addChild("cavity")
    cav.addObject("MeshOBJLoader", name="cl", filename=base.P("mesh", f"cavity_{tag}.obj"),
                  flipNormals=FLIP)
    cav.addObject("MeshTopology", src="@cl", name="topo")
    cmo = cav.addObject("MechanicalObject", name="cavity", template="Vec3")
    try:
        ff = cav.addObject("SurfacePressureForceField", name="pressure", pressure=0.0, pulseMode=False,
                           useTangentStiffness=TANGENT)
    except Exception:
        ff = cav.addObject("SurfacePressureForceField", name="pressure", pressure=0.0, pulseMode=False)
    print(f"[diag-static] pressure load stiffness (useTangentStiffness) = {TANGENT}, flipped normals = {FLIP}", flush=True)
    cav.addObject("BarycentricMapping")

    mk = f.addChild("markers")
    mmo = mk.addObject("MechanicalObject", name="markers", template="Vec3", position=marker_pts,
                       showObject=True, showObjectScale=4, showColor=[1, 0, 0, 1])
    mk.addObject("BarycentricMapping")

    visu = f.addChild("visual")
    visu.addObject("MeshOBJLoader", name="vl", filename=base.P("mesh", f"surface_{tag}.obj"))
    visu.addObject("OglModel", src="@vl", color=[0.85, 0.85, 0.95, 1.0])
    visu.addObject("BarycentricMapping")

    # triangles of the cavity (for the volume check)
    tris = []
    for line in open(base.P("mesh", f"cavity_{tag}.obj")):
        s = line.split()
        if s and s[0] == "f":
            tris.append([int(v.split("/")[0]) - 1 for v in s[1:4]])
    ctrl = StaticController(name="diag", ff=ff, markers=mmo, cav=cmo, params=params, solver=solver)
    ctrl.kwtris = tris
    root.addObject(ctrl)
    return root
