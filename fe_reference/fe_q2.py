"""
Quadratic (27-node Lagrange hexahedron, Q2) version of the reference solver.

The finger geometry is a union of axis-aligned boxes, so it is meshed exactly by a structured grid of
hexahedra.  Quadratic elements do not suffer from the bending locking of linear tetrahedra and therefore
give mesh-converged results with few unknowns.  Same physics as fe_solver.py / the SOFA scene:
compressible Mooney-Rivlin, follower pressure on the cavity surface (9-node faces), clamp x <= clamp_length,
half model with symmetry plane y = 0, quasi-static Newton-Raphson.

Usage
  python fe_reference/fe_q2.py --h 2 --nthin 1 --normalized --pmax 0.08 --steps 40 --out results/q2_h2.csv
  python fe_reference/fe_q2.py --h 2 --material material/material.json --pmax 120 --steps 30
"""
import argparse, json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "design"))
import generate_geometry as G  # noqa: E402
from fe_solver import FingerModel, MooneyRivlin, material_from_json, write_results_csv  # noqa: E402

# 1-D quadratic Lagrange on [-1, 1], nodes -1, 0, 1
def L1(x):
    return np.stack([0.5 * x * (x - 1), 1 - x ** 2, 0.5 * x * (x + 1)], -1)

def dL1(x):
    return np.stack([x - 0.5, -2 * x, x + 0.5], -1)

GP3 = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]); GW3 = np.array([5 / 9, 8 / 9, 5 / 9])
LOC = np.array([(a, b, c) for a in range(3) for b in range(3) for c in range(3)])  # local node -> (a,b,c)


class Q2Model(FingerModel):
    def __init__(self, params, material, h=2.0, hz=None, nthin=1, gravity=False, density=0.0):
        self.p = params; self.mat = material
        g = G.generate(params, h, half=True, sim=True, hz=hz, nthin=nthin)
        lab = g["lab"]; gx, gy, gz = g["grid"]
        self.grid, self.lab = (gx, gy, gz), lab
        q = [np.empty(2 * len(a) - 1) for a in (gx, gy, gz)]
        for qa, a in zip(q, (gx, gy, gz)):
            qa[0::2] = a; qa[1::2] = 0.5 * (a[:-1] + a[1:])
        self.q = q
        nq = [len(a) for a in q]
        I, J, K = np.nonzero(lab == G.SOLID)
        self.cells = np.stack([I, J, K], 1)
        gidx = (2 * self.cells[:, None, :] + LOC[None, :, :])               # (ne,27,3) q-grid indices
        flat = (gidx[..., 0] * nq[1] + gidx[..., 1]) * nq[2] + gidx[..., 2]
        used, inv = np.unique(flat, return_inverse=True)
        self.E = inv.reshape(flat.shape)                                  # (ne,27) node ids
        ijk = np.stack(np.unravel_index(used, nq), 1)
        self.X = np.stack([q[0][ijk[:, 0]], q[1][ijk[:, 1]], q[2][ijk[:, 2]]], 1)
        self.remap = -np.ones(np.prod(nq), dtype=np.int64); self.remap[used] = np.arange(len(used))
        self.nq = nq
        n = len(self.X); self.ndof = 3 * n
        # element size (affine boxes)
        hx = gx[I + 1] - gx[I]; hy = gy[J + 1] - gy[J]; hzz = gz[K + 1] - gz[K]
        self.hcell = np.stack([hx, hy, hzz], 1)
        # Gauss points 3x3x3
        xi = np.array([(a, b, c) for a in GP3 for b in GP3 for c in GP3])
        w = np.array([a * b * c for a in GW3 for b in GW3 for c in GW3])
        Lx, Ly, Lz = L1(xi[:, 0]), L1(xi[:, 1]), L1(xi[:, 2])
        dLx, dLy, dLz = dL1(xi[:, 0]), dL1(xi[:, 1]), dL1(xi[:, 2])
        a, b, c = LOC[:, 0], LOC[:, 1], LOC[:, 2]
        N = Lx[:, a] * Ly[:, b] * Lz[:, c]                                     # (27g,27n)
        dNxi = np.stack([dLx[:, a] * Ly[:, b] * Lz[:, c], Lx[:, a] * dLy[:, b] * Lz[:, c],
                         Lx[:, a] * Ly[:, b] * dLz[:, c]], -1)                # (27g,27n,3)
        self.Ngp = N
        # dN/dX = dN/dxi * 2/h  (per element)
        self.dN = dNxi[None, :, :, :] * (2.0 / self.hcell)[:, None, None, :]    # (ne,27g,27n,3)
        self.wdet = w[None, :] * np.prod(self.hcell / 2.0, 1)[:, None]         # (ne,27g)
        assert np.all(self.wdet > 0)
        dofs = (3 * self.E[:, :, None] + np.arange(3)[None, None, :]).reshape(len(self.E), -1)  # (ne,81)
        self.edofs = dofs
        self.rows = np.repeat(dofs, 81, axis=1).ravel(); self.cols = np.tile(dofs, (1, 81)).ravel()
        # BCs
        fixed = np.zeros((n, 3), bool)
        fixed[self.X[:, 0] <= params["clamp_length"] + 1e-9, :] = True
        fixed[np.abs(self.X[:, 1]) < 1e-9, 1] = True
        self.free = np.nonzero(~fixed.ravel())[0]
        # cavity faces (9-node), oriented outward of the cavity
        quads = G.boundary_quads(lab, gx, gy, gz, G.CAVITY, {G.SOLID, G.OUTSIDE})
        quads = [qd for qd in quads if not all(cc[1] == 0 for cc in qd)]
        F9 = []
        for qd in quads:
            c0, c1, c3 = np.array(qd[0]), np.array(qd[1]), np.array(qd[3])
            nodes = []
            for s in range(3):
                for t in range(3):
                    gi = 2 * c0 + s * (c1 - c0) + t * (c3 - c0)
                    nodes.append(self.remap[(gi[0] * nq[1] + gi[1]) * nq[2] + gi[2]])
            F9.append(nodes)
        self.F9 = np.array(F9)
        assert (self.F9 >= 0).all()
        s_, t_ = np.meshgrid(GP3, GP3, indexing="ij"); s_, t_ = s_.ravel(), t_.ravel()
        wf = np.outer(GW3, GW3).ravel()
        Ls, Lt, dLs, dLt = L1(s_), L1(t_), dL1(s_), dL1(t_)
        sa = np.array([s for s in range(3) for t in range(3)]); ta = np.array([t for s in range(3) for t in range(3)])
        self.fN = Ls[:, sa] * Lt[:, ta]; self.fNs = dLs[:, sa] * Lt[:, ta]; self.fNt = Ls[:, sa] * dLt[:, ta]
        self.fw = wf
        # surface (for figures): exterior quads of solid cells as 4-node corners
        self.surf_quads = G.boundary_quads(lab, gx, gy, gz, G.SOLID, {G.OUTSIDE, G.CAVITY})
        # gravity
        self.fg = np.zeros(self.ndof)
        if gravity and density > 0:
            wgt = density * 9.81
            nodal = np.zeros(n)
            np.add.at(nodal, self.E.ravel(), (self.wdet[:, :, None] * self.Ngp[None]).sum(1).ravel())
            self.fg[2::3] = -wgt * nodal
        # markers
        mz = params["marker_z"]; yW = params["width_W"] / 2
        self.marker_x = list(params["marker_x"])
        self.markers = [self.locate(np.array([x, yW, mz])) for x in self.marker_x]
        self.ia = self.marker_x.index(params["angle_markers"][0]); self.ib = self.marker_x.index(params["angle_markers"][1])
        self.T = self.E  # for compatibility (fields output)

    def locate(self, pt):
        gx, gy, gz = self.grid
        cand = np.nonzero(self.lab == G.SOLID)
        for e, (i, j, k) in enumerate(self.cells):
            if gx[i] - 1e-9 <= pt[0] <= gx[i + 1] + 1e-9 and gy[j] - 1e-9 <= pt[1] <= gy[j + 1] + 1e-9 \
                    and gz[k] - 1e-9 <= pt[2] <= gz[k + 1] + 1e-9:
                xi = 2 * (pt - np.array([gx[i], gy[j], gz[k]])) / self.hcell[e] - 1
                Nv = L1(np.array([xi[0]]))[0][LOC[:, 0]] * L1(np.array([xi[1]]))[0][LOC[:, 1]] * L1(np.array([xi[2]]))[0][LOC[:, 2]]
                return (e, Nv)
        raise ValueError("marker outside mesh")

    def exterior_faces9(self, include_cavity=True):
        """9-node exterior faces of solid cells (outward oriented) + owning element index."""
        lab = self.lab; nq = self.nq
        nx, ny, nz = lab.shape
        pad = np.zeros((nx + 2, ny + 2, nz + 2), dtype=np.int8); pad[1:-1, 1:-1, 1:-1] = lab
        other = {G.OUTSIDE, G.CAVITY} if include_cavity else {G.OUTSIDE}
        cell_id = -np.ones(lab.shape, dtype=np.int64)
        cell_id[tuple(self.cells.T)] = np.arange(len(self.cells))
        F, owner = [], []
        for e, (i, j, k) in enumerate(self.cells):
            for axis in range(3):
                for sgn in (-1, 1):
                    off = [0, 0, 0]; off[axis] = sgn
                    nb = pad[i + 1 + off[0], j + 1 + off[1], k + 1 + off[2]]
                    if nb not in other:
                        continue
                    if axis == 1 and sgn == -1 and j == 0:
                        continue  # symmetry plane
                    a1, a2 = [a for a in range(3) if a != axis]
                    base = np.array([2 * i, 2 * j, 2 * k]); base[axis] += 2 if sgn == 1 else 0
                    u = np.zeros(3, int); u[a1] = 1; v = np.zeros(3, int); v[a2] = 1
                    cyclic = (a1 - axis) % 3 == 1
                    if (1 if cyclic else -1) != sgn:
                        u, v = v, u
                    nodes = [self.remap[((base + s * u + t * v)[0] * nq[1] + (base + s * u + t * v)[1]) * nq[2]
                                        + (base + s * u + t * v)[2]] for s in range(3) for t in range(3)]
                    F.append(nodes); owner.append(e)
        return np.array(F), np.array(owner)

    def marker_pos(self, x):
        return np.array([(w[:, None] * x[self.E[e]]).sum(0) for e, w in self.markers])

    def F_of(self, x):
        return np.einsum("eai,egaj->egij", x[self.E], self.dN)

    def internal(self, x, with_K=False):
        F = self.F_of(x)
        ne, ng = F.shape[:2]
        Ff = F.reshape(-1, 3, 3)
        if np.any(np.linalg.det(Ff) <= 0):
            return None, None
        P = self.mat.P(Ff).reshape(ne, ng, 3, 3)
        fe = np.einsum("eg,egij,egaj->eai", self.wdet, P, self.dN).reshape(ne, -1)
        fint = np.zeros(self.ndof); np.add.at(fint, self.edofs.ravel(), fe.ravel())
        K = None
        if with_K:
            A = self.mat.tangent(Ff).reshape(ne, ng, 3, 3, 3, 3)
            Ke = np.empty((ne, 81, 81))
            for e0 in range(0, ne, 400):  # chunks to limit memory
                sl = slice(e0, e0 + 400)
                tmp = np.einsum("egaj,egijkl->egaikl", self.dN[sl], A[sl] * self.wdet[sl][:, :, None, None, None, None])
                Ke[sl] = np.einsum("egaikl,egbl->eaibk", tmp, self.dN[sl]).reshape(-1, 81, 81)
            K = sp.csr_matrix((Ke.ravel(), (self.rows, self.cols)), shape=(self.ndof, self.ndof))
            K = 0.5 * (K + K.T)
        return fint, K

    def _face_geom(self, x):
        v = x[self.F9]                                       # (nf,9,3)
        xs = np.einsum("gn,fni->fgi", self.fNs, v); xt = np.einsum("gn,fni->fgi", self.fNt, v)
        return v, xs, xt

    def pressure_force(self, x, p):
        v, xs, xt = self._face_geom(x)
        nA = np.cross(xs, xt) * self.fw[None, :, None]           # (nf,g,3)
        fa = p * np.einsum("gn,fgi->fni", self.fN, nA)          # (nf,9,3)
        f = np.zeros((len(x), 3)); np.add.at(f, self.F9.ravel(), fa.reshape(-1, 3))
        return f.ravel()

    def pressure_stiffness(self, x, p):
        v, xs, xt = self._face_geom(x)
        def skew(a):
            Z = np.zeros(a.shape[:-1] + (3, 3))
            Z[..., 0, 1] = -a[..., 2]; Z[..., 0, 2] = a[..., 1]; Z[..., 1, 0] = a[..., 2]
            Z[..., 1, 2] = -a[..., 0]; Z[..., 2, 0] = -a[..., 1]; Z[..., 2, 1] = a[..., 0]
            return Z
        Sxs, Sxt = skew(xs), skew(xt)                            # (nf,g,3,3)
        # d(xs x xt)/dx_b = Ns_b * (-[xt]x) + Nt_b * [xs]x
        B = (-np.einsum("gb,fgij->fgbij", self.fNs, Sxt) + np.einsum("gb,fgij->fgbij", self.fNt, Sxs))
        Kf = p * np.einsum("g,ga,fgbij->faibj", self.fw, self.fN, B).reshape(len(self.F9), 27, 27)
        d = (3 * self.F9[:, :, None] + np.arange(3)[None, None, :]).reshape(len(self.F9), 27)
        rows = np.repeat(d, 27, axis=1).ravel(); cols = np.tile(d, (1, 27)).ravel()
        return sp.csr_matrix((Kf.ravel(), (rows, cols)), shape=(self.ndof, self.ndof))

    def tangent(self, x, p):
        _, K = self.internal(x, with_K=True)
        Kt = (K - self.pressure_stiffness(x, p)).tocsc()
        return spla.splu(Kt[self.free][:, self.free], permc_spec="MMD_AT_PLUS_A")

    def cavity_volume(self, x):
        v, xs, xt = self._face_geom(x)
        xg = np.einsum("gn,fni->fgi", self.fN, v)
        return float(np.einsum("fgi,fgi,g->", xg, np.cross(xs, xt), self.fw) / 3.0)

    def strains(self, x):
        F = self.F_of(x).reshape(-1, 3, 3)
        ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", F, F))
        lam = np.sqrt(np.clip(ev, 1e-12, None))
        e = np.log(lam[:, -1]).reshape(len(self.E), -1)
        return e.max(1), e  # per element max over Gauss points, all Gauss points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=os.path.join(ROOT, "design", "params.json"))
    ap.add_argument("--material", default=os.path.join(ROOT, "material", "material.json"))
    ap.add_argument("--h", type=float, default=2.0)
    ap.add_argument("--hz", type=float, default=None)
    ap.add_argument("--nthin", type=int, default=1)
    ap.add_argument("--normalized", action="store_true")
    ap.add_argument("--ratio", type=float, default=0.25)
    ap.add_argument("--nu", type=float, default=0.45)
    ap.add_argument("--pmax", type=float, default=0.08)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--gravity", action="store_true")
    ap.add_argument("--linear-only", action="store_true", help="only the small-pressure linear response")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "reference_results.csv"))
    a = ap.parse_args()
    params = json.load(open(a.params))
    if a.normalized:
        mu0 = 1.0; C10 = mu0 / 2 / (1 + a.ratio); C01 = a.ratio * C10
        K = mu0 * 2 * (1 + a.nu) / (3 * (1 - 2 * a.nu))
        mat = MooneyRivlin(C10, C01, K); density = 0.0; scale = 1.0
        note = f"NORMALIZED run (Q2 hexahedra h={a.h} hz={a.hz} nthin={a.nthin}): pressure column = p/mu0 ; C01/C10={a.ratio}, nu0={a.nu}"
        pressures = np.linspace(0, a.pmax, a.steps + 1)[1:]
    else:
        mat, md = material_from_json(a.material); density = md.get("density_kg_per_mm3", 0.0); scale = 1000.0
        note = f"Reference FE solver, Q2 hexahedra (h={a.h}, hz={a.hz}, nthin={a.nthin}); C10={mat.C10} C01={mat.C01} K={mat.K} MPa; {md.get('source','')}"
        pressures = np.linspace(0, a.pmax / 1000.0, a.steps + 1)[1:]
    t0 = time.time()
    m = Q2Model(params, mat, h=a.h, hz=a.hz, nthin=a.nthin, gravity=a.gravity, density=density)
    print(f"Q2 mesh: {len(m.E)} hexahedra, {len(m.X)} nodes, {len(m.free)} free dofs, {len(m.F9)} cavity faces "
          f"(setup {time.time()-t0:.1f}s)", flush=True)
    if a.linear_only:
        pe = 1e-4 * (1.0 if a.normalized else 1.0)
        fe = m.pressure_force(m.X, pe); _, K = m.internal(m.X, True)
        du = np.zeros(m.ndof); du[m.free] = spla.splu(K[m.free][:, m.free].tocsc(), permc_spec="MMD_AT_PLUS_A").solve(fe[m.free])
        th = m.angle(m.X + du.reshape(-1, 3))
        print(f"linear: theta per p/mu0 = 1e-4 : {th:.4f} deg   ({time.time()-t0:.0f}s)")
        f = os.path.join(ROOT, "results", "linear_mesh_study.json")
        old = json.load(open(f)) if os.path.exists(f) else {}
        old[f"Q2_h{a.h:g}_hz{a.hz}_n{a.nthin}"] = dict(nodes=len(m.X), hexes=len(m.E), theta_per_1e4=th)
        json.dump(old, open(f, "w"), indent=2)
        return
    out, snaps, x = m.solve(pressures, save_at=set(range(len(pressures))))
    print(f"done in {time.time()-t0:.1f}s")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    write_results_csv(a.out, out, m.marker_x, scale, note)
    np.savez_compressed(os.path.splitext(a.out)[0] + "_fields.npz", X=m.X, E=m.E, p=np.array(sorted(snaps)),
                        x=np.array([snaps[k] for k in sorted(snaps)]), cells=m.cells,
                        gx=m.grid[0], gy=m.grid[1], gz=m.grid[2])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
