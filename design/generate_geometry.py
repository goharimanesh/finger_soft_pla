"""
Parametric geometry and mesh generator for the Soft PLA PneuNet finger.

The finger is defined as a set of axis-aligned boxes (solid additions and
air-cavity subtractions).  All box faces are aligned with one global
rectilinear grid, which gives
  * an exact, watertight, low-polygon STL for printing (coarse grid),
  * a conforming tetrahedral volume mesh for FE simulation (refined grid,
    each hexahedral cell split into 6 Kuhn tetrahedra),
  * a closed cavity surface whose nodes coincide with volume-mesh nodes
    (used by the SOFA SurfacePressureConstraint and the reference solver).

Usage
    python design/generate_geometry.py                 # default h = 1.0 mm
    python design/generate_geometry.py --h 0.6 --tag fine
Outputs go to ../mesh (meshes) and ../design/stl (printable parts).
"""
import argparse, json, os, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SOLID, CAVITY, OUTSIDE = 1, 2, 0


# --------------------------------------------------------------------------
# 1. Geometry as boxes
# --------------------------------------------------------------------------
def build_boxes(p, sim=False):
    W, H, tb, t = p["width_W"], p["total_height_H"], p["base_thickness"], p["wall_thickness_t"]
    N, lc, g, Lr = p["n_chambers"], p["chamber_length_lc"], p["chamber_gap_g"], p["root_length"]
    cw, chh = p["channel_width"], p["channel_height"]
    L = Lr + N * lc + (N - 1) * g
    y0, y1 = -W / 2, W / 2
    solids, cavities = [], []
    solids.append(((0, L), (y0, y1), (0, tb)))          # strain-limiting base
    solids.append(((0, Lr), (y0, y1), (0, H)))          # root / clamp block
    x_starts = [Lr + i * (lc + g) for i in range(N)]
    for i, x0 in enumerate(x_starts):
        solids.append(((x0, x0 + lc), (y0, y1), (0, H)))                      # chamber shell
        cavities.append(((x0 + t, x0 + lc - t), (y0 + t, y1 - t), (tb, H - t)))  # chamber air
        if i < N - 1:                                                          # bridge tube in gap
            solids.append(((x0 + lc, x0 + lc + g), (-cw / 2 - t, cw / 2 + t), (0, tb + chh + t)))
    # main air channel: from inlet (x=0) into the last chamber
    # (simulation meshes: the inlet part of the channel lying inside the rigidly clamped
    #  zone is filled, so that the cavity surface is closed and attached to solid nodes)
    x_in = p["clamp_length"] if sim else 0.0
    cavities.append(((x_in, x_starts[-1] + t), (-cw / 2, cw / 2), (tb, tb + chh)))
    return solids, cavities, L, x_starts


def breakpoints(boxes, axis, extra=()):
    v = set(extra)
    for b in boxes:
        v.add(round(b[axis][0], 6)); v.add(round(b[axis][1], 6))
    return np.array(sorted(v))


def refine(bp, h, t_wall, nthin=2):
    """Subdivide breakpoint intervals: target size h, and >= nthin cells through thin walls."""
    out = [bp[0]]
    for a, b in zip(bp[:-1], bp[1:]):
        L = b - a
        n = max(1, int(np.ceil(L / h - 1e-9)))
        if h < 1e3 and L <= t_wall + 1e-6:
            n = max(n, nthin)
        out.extend(list(a + (b - a) * np.arange(1, n + 1) / n))
    return np.array(out)


def classify(gx, gy, gz, solids, cavities):
    cx, cy, cz = [(g[:-1] + g[1:]) / 2 for g in (gx, gy, gz)]
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
    lab = np.zeros(X.shape, dtype=np.int8)
    def inside(b):
        return ((X > b[0][0]) & (X < b[0][1]) & (Y > b[1][0]) & (Y < b[1][1]) & (Z > b[2][0]) & (Z < b[2][1]))
    for b in solids:
        lab[inside(b)] = SOLID
    for b in cavities:
        lab[inside(b)] = CAVITY
    return lab


# --------------------------------------------------------------------------
# 2. Surfaces (quads -> triangles) and volume mesh (Kuhn tets)
# --------------------------------------------------------------------------
def node_id(i, j, k, ny, nz):
    return (i * ny + j) * nz + k


# local corner offsets of a hexahedral cell
def boundary_quads(lab, gx, gy, gz, own, other_set):
    """Faces of cells labelled `own` whose neighbour label is in other_set.
    Returns quads as (4 grid-index triplets) oriented with outward normal (out of `own`)."""
    nx, ny, nz = lab.shape
    pad = np.zeros((nx + 2, ny + 2, nz + 2), dtype=np.int8)  # outside = 0
    pad[1:-1, 1:-1, 1:-1] = lab
    quads = []
    I, J, K = np.nonzero(lab == own)
    for axis in range(3):
        for sgn in (-1, 1):
            off = [0, 0, 0]; off[axis] = sgn
            nb = pad[I + 1 + off[0], J + 1 + off[1], K + 1 + off[2]]
            sel = np.isin(nb, list(other_set))
            for i, j, k in zip(I[sel], J[sel], K[sel]):
                # face at index plane c = (i or i+1) along axis
                base = [i, j, k]
                if sgn == 1:
                    base[axis] += 1
                a1, a2 = [a for a in range(3) if a != axis]
                def pt(u, v):
                    q = list(base); q[a1] += u; q[a2] += v; return tuple(q)
                quad = [pt(0, 0), pt(1, 0), pt(1, 1), pt(0, 1)]
                # orientation: (a1 x a2) is +axis for cyclic (axis,a1,a2); flip so normal = sgn*axis
                cyclic = (a1 - axis) % 3 == 1
                normal_sign = 1 if cyclic else -1
                if normal_sign != sgn:
                    quad = quad[::-1]
                quads.append(quad)
    return quads


def quads_to_tris(quads):
    tris = []
    for q in quads:
        tris.append((q[0], q[1], q[2])); tris.append((q[0], q[2], q[3]))
    return tris


def kuhn_tets(lab, own=SOLID):
    """6 tetrahedra per solid cell, conforming Kuhn (Freudenthal) split."""
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    I, J, K = np.nonzero(lab == own)
    base = np.stack([I, J, K], 1)
    tets = []
    for pmt in perms:
        e = np.eye(3, dtype=int)
        v0 = base
        v1 = v0 + e[pmt[0]]
        v2 = v1 + e[pmt[1]]
        v3 = v0 + 1
        tets.append(np.stack([v0, v1, v2, v3], 1))
    return np.concatenate(tets, 0)  # (nt,4,3) grid indices


def coords_of(idx, gx, gy, gz):
    idx = np.asarray(idx)
    return np.stack([gx[idx[..., 0]], gy[idx[..., 1]], gz[idx[..., 2]]], -1)


def compact(tets_idx, tri_sets, gshape):
    """Renumber grid nodes used by tets; map triangle sets to the same numbering."""
    nx, ny, nz = gshape
    flat = lambda a: (a[..., 0] * ny + a[..., 1]) * nz + a[..., 2]
    tf = flat(tets_idx)
    used = np.unique(tf)
    remap = -np.ones(nx * ny * nz, dtype=np.int64); remap[used] = np.arange(len(used))
    out_tris = []
    for tris in tri_sets:
        tf2 = flat(np.asarray(tris))
        out_tris.append(remap[tf2])
    grid_xyz = np.stack(np.unravel_index(used, (nx, ny, nz)), 1)
    return remap[tf], out_tris, grid_xyz


# --------------------------------------------------------------------------
# 3. Writers
# --------------------------------------------------------------------------
def write_stl(path, verts, tris, name="part"):
    v = verts[tris]  # (n,3,3)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    with open(path, "wb") as f:
        f.write(name.encode().ljust(80, b" ")[:80])
        f.write(struct.pack("<I", len(tris)))
        rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"] = n; rec["v"] = v
        f.write(rec.tobytes())


def write_stl_ascii(path, verts, tris, name="part"):
    v = verts[tris]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    with open(path, "w") as f:
        f.write(f"solid {name}\n")
        for nn, tri in zip(n, v):
            f.write(f" facet normal {nn[0]:.6e} {nn[1]:.6e} {nn[2]:.6e}\n  outer loop\n")
            for p in tri:
                f.write(f"   vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            f.write("  endloop\n endfacet\n")
        f.write(f"endsolid {name}\n")


def write_vtk_tets(path, verts, tets, cell_data=None, point_data=None, title="soft finger"):
    with open(path, "w") as f:
        f.write(f"# vtk DataFile Version 3.0\n{title}\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(verts)} double\n")
        np.savetxt(f, verts, fmt="%.9g")
        f.write(f"CELLS {len(tets)} {5 * len(tets)}\n")
        np.savetxt(f, np.hstack([np.full((len(tets), 1), 4), tets]), fmt="%d")
        f.write(f"CELL_TYPES {len(tets)}\n")
        np.savetxt(f, np.full(len(tets), 10), fmt="%d")
        if cell_data:
            f.write(f"CELL_DATA {len(tets)}\n")
            for k, v in cell_data.items():
                f.write(f"SCALARS {k} double 1\nLOOKUP_TABLE default\n"); np.savetxt(f, v, fmt="%.6g")
        if point_data:
            f.write(f"POINT_DATA {len(verts)}\n")
            for k, v in point_data.items():
                if v.ndim == 2:
                    f.write(f"VECTORS {k} double\n"); np.savetxt(f, v, fmt="%.6g")
                else:
                    f.write(f"SCALARS {k} double 1\nLOOKUP_TABLE default\n"); np.savetxt(f, v, fmt="%.6g")


def write_obj(path, verts, tris):
    """Indexed OBJ (shared vertices) - used for the SOFA cavity/visual meshes."""
    used = np.unique(tris)
    remap = -np.ones(len(verts), dtype=np.int64); remap[used] = np.arange(len(used))
    with open(path, "w") as f:
        for p in verts[used]:
            f.write(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        for t in remap[tris] + 1:
            f.write(f"f {t[0]} {t[1]} {t[2]}\n")


def write_msh22(path, verts, tets):
    with open(path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n%d\n" % len(verts))
        for i, p in enumerate(verts):
            f.write(f"{i + 1} {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
        f.write("$EndNodes\n$Elements\n%d\n" % len(tets))
        for i, t in enumerate(tets):
            f.write(f"{i + 1} 4 2 1 1 {t[0] + 1} {t[1] + 1} {t[2] + 1} {t[3] + 1}\n")
        f.write("$EndElements\n")


# --------------------------------------------------------------------------
# 4. Checks
# --------------------------------------------------------------------------
def check_watertight(tris):
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    und = np.sort(e, 1)
    _, cnt = np.unique(und, axis=0, return_counts=True)
    # directed edges must each appear once and be matched by opposite direction
    _, dcnt = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(cnt == 2) and np.all(dcnt == 1))


def enclosed_volume(verts, tris):
    v = verts[tris]
    return np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0


def locate_points(pts, verts, tets):
    """Return (tet index, barycentric weights) for each point (reference config)."""
    X = verts[tets]  # (nt,4,3)
    T = np.stack([X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]], 2)  # (nt,3,3)
    Tinv = np.linalg.inv(T)
    res = []
    for p in pts:
        lam = np.einsum("nij,nj->ni", Tinv, p - X[:, 0])
        w = np.concatenate([1 - lam.sum(1, keepdims=True), lam], 1)
        mn = w.min(1)
        k = int(np.argmax(mn))
        if mn[k] < -1e-7:
            raise ValueError(f"point {p} not inside mesh")
        res.append((k, w[k]))
    return res


# --------------------------------------------------------------------------
def generate(p, h, half=False, sim=False, hz=None, nthin=2):
    solids, cavities, L, xs = build_boxes(p, sim)
    allb = solids + cavities
    bx = breakpoints(allb, 0, [p["clamp_length"]] + list(p["marker_x"]))
    by = breakpoints(allb, 1, [0.0])
    bz = breakpoints(allb, 2, [p["marker_z"]])
    if half:
        by = by[by >= 0]
    gx = refine(bx, h, p["wall_thickness_t"], nthin)
    gy = refine(by, h, p["wall_thickness_t"], nthin)
    gz = refine(bz, hz if hz else h, p["wall_thickness_t"], nthin)
    lab = classify(gx, gy, gz, solids, cavities)
    if half:  # cells already restricted by grid (y>=0)
        pass
    tet_idx = kuhn_tets(lab)
    solid_q = boundary_quads(lab, gx, gy, gz, SOLID, {OUTSIDE, CAVITY})
    cav_q = boundary_quads(lab, gx, gy, gz, CAVITY, {SOLID, OUTSIDE})
    if half:  # drop artificial faces on the symmetry plane y=0
        solid_q = [q for q in solid_q if not all(c[1] == 0 for c in q)]
        cav_q = [q for q in cav_q if not all(c[1] == 0 for c in q)]
    tets, (stris, ctris), gidx = compact(tet_idx, [quads_to_tris(solid_q), quads_to_tris(cav_q)], (len(gx), len(gy), len(gz)))
    verts = coords_of(gidx, gx, gy, gz)
    # positive orientation
    X = verts[tets]
    vol = np.einsum("ij,ij->i", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0])) / 6
    neg = vol < 0
    tets[neg] = tets[neg][:, [0, 2, 1, 3]]
    return dict(verts=verts, tets=tets, surf=stris, cavity=ctris, lab=lab, grid=(gx, gy, gz), L=L, x_starts=xs,
                solids=solids, cavities=cavities)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=os.path.join(HERE, "params.json"))
    ap.add_argument("--h", type=float, default=1.0, help="target element size [mm]")
    ap.add_argument("--hz", type=float, default=None, help="element size in z (through the base); default = h")
    ap.add_argument("--nthin", type=int, default=2, help="min. number of cells through the 1.2 mm walls")
    ap.add_argument("--tag", default="", help="suffix for output mesh files")
    ap.add_argument("--no-print-stl", action="store_true")
    a = ap.parse_args()
    p = json.load(open(a.params))
    os.makedirs(os.path.join(ROOT, "mesh"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "stl"), exist_ok=True)
    tag = a.tag or (f"h{a.h:g}" + (f"_z{a.hz:g}" if a.hz else "") + (f"_n{a.nthin}" if a.nthin != 2 else "")).replace(".", "p")

    # ---- printable geometry (coarse = exact boxes) ----
    if not a.no_print_stl:
        g = generate(p, 1e9)
        assert check_watertight(g["surf"]), "printable STL not watertight"
        assert check_watertight(g["cavity"]), "cavity STL not watertight"
        vs = enclosed_volume(g["verts"], g["surf"]); vc = enclosed_volume(g["verts"], g["cavity"])
        write_stl(os.path.join(HERE, "stl", "soft_finger.stl"), g["verts"], g["surf"], "soft_finger")
        write_stl_ascii(os.path.join(HERE, "stl", "soft_finger_ascii.stl"), g["verts"], g["surf"], "soft_finger")
        write_stl(os.path.join(HERE, "stl", "cavity.stl"), g["verts"], g["cavity"], "cavity")
        info = dict(length_mm=g["L"], width_mm=p["width_W"], height_mm=p["total_height_H"],
                    solid_volume_mm3=round(vs, 3), cavity_volume_mm3=round(vc, 3),
                    n_triangles=int(len(g["surf"])), chamber_x_starts=g["x_starts"])
        json.dump(info, open(os.path.join(HERE, "stl", "geometry_info.json"), "w"), indent=2)
        print("printable STL:", info)

    # ---- simulation meshes: full (SOFA) and half (reference solver, symmetry y=0) ----
    for half in (False, True):
        g = generate(p, a.h, half=half, sim=True, hz=a.hz, nthin=a.nthin)
        sfx = ("half_" if half else "") + tag
        V, T = g["verts"], g["tets"]
        if not half:
            assert check_watertight(g["cavity"]), "cavity mesh not watertight"
        write_vtk_tets(os.path.join(ROOT, "mesh", f"finger_{sfx}.vtk"), V, T)
        if not half:
            write_msh22(os.path.join(ROOT, "mesh", f"finger_{sfx}.msh"), V, T)
            write_stl(os.path.join(ROOT, "mesh", f"cavity_{sfx}.stl"), V, g["cavity"], "cavity")
            write_stl(os.path.join(ROOT, "mesh", f"surface_{sfx}.stl"), V, g["surf"], "surface")
            write_obj(os.path.join(ROOT, "mesh", f"cavity_{sfx}.obj"), V, g["cavity"])
            write_obj(os.path.join(ROOT, "mesh", f"surface_{sfx}.obj"), V, g["surf"])
        np.savez_compressed(os.path.join(ROOT, "mesh", f"finger_{sfx}.npz"), verts=V, tets=T, surf=g["surf"],
                            cavity=g["cavity"], L=g["L"])
        print(f"mesh {sfx}: {len(V)} nodes, {len(T)} tets, cavity tris {len(g['cavity'])}")


if __name__ == "__main__":
    main()
