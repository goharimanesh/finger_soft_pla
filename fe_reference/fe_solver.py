"""
Reference nonlinear finite element solver for the pneumatic Soft PLA finger.

Same model ingredients as the SOFA scene (sofa/soft_finger_scene.py):
  * linear tetrahedra (same generated mesh; half model with symmetry plane y = 0),
  * compressible Mooney-Rivlin law
        W = C10 (I1bar - 3) + C01 (I2bar - 3) + K/2 (ln J)^2,
  * uniform follower pressure on the closed cavity surface (f_k = p A n / 3),
  * rigid clamp of all nodes with x <= clamp_length,
  * quasi-static equilibrium (Newton-Raphson with line search, load stepping).
Gravity can be switched on (--gravity) using the density in material.json.

Units: mm, N, MPa  (pressure input/output in kPa in the CSV).

Usage examples
  python fe_reference/fe_solver.py --mesh mesh/finger_half_h1p5.npz \
        --material material/material.json --pmax 60 --steps 30
  python fe_reference/fe_solver.py --normalized --pmax 0.4   # p/mu0 (mu0 = 1)
"""
import argparse, json, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "design"))
from generate_geometry import locate_points, write_vtk_tets  # noqa: E402


# ---------------------------------------------------------------- material
class MooneyRivlin:
    def __init__(self, C10, C01, K):
        self.C10, self.C01, self.K = C10, C01, K

    @property
    def mu0(self):
        return 2 * (self.C10 + self.C01)

    def P(self, F):
        """First Piola-Kirchhoff stress, F: (n,3,3)."""
        J = np.linalg.det(F)
        Finv = np.linalg.inv(F)
        FinvT = np.transpose(Finv, (0, 2, 1))
        C = np.einsum("nki,nkj->nij", F, F)
        I1 = np.einsum("nii->n", C)
        I2 = 0.5 * (I1 ** 2 - np.einsum("nij,nji->n", C, C))
        J23 = J ** (-2.0 / 3.0)
        J43 = J23 ** 2
        FC = np.einsum("nik,nkj->nij", F, C)
        dI1b = J23[:, None, None] * (2 * F - (2.0 / 3.0) * I1[:, None, None] * FinvT)
        dI2b = J43[:, None, None] * (2 * I1[:, None, None] * F - 2 * FC - (4.0 / 3.0) * I2[:, None, None] * FinvT)
        Pv = (self.K * np.log(J))[:, None, None] * FinvT
        return self.C10 * dI1b + self.C01 * dI2b + Pv

    def tangent(self, F, eps=1e-6):
        """dP/dF by central differences, returns (n,3,3,3,3)."""
        n = F.shape[0]
        A = np.zeros((n, 3, 3, 3, 3))
        for k in range(3):
            for l in range(3):
                dF = np.zeros((3, 3)); dF[k, l] = eps
                A[:, :, :, k, l] = (self.P(F + dF) - self.P(F - dF)) / (2 * eps)
        return A

    def uniaxial_nominal_stress(self, lam):
        """Incompressible-limit uniaxial nominal stress (for reporting)."""
        return 2 * (1 - lam ** -3) * (lam * self.C10 + self.C01)


# ---------------------------------------------------------------- model
class FingerModel:
    def __init__(self, mesh_npz, params, material, gravity=False, density=0.0):
        m = np.load(mesh_npz)
        self.X = m["verts"].astype(float)
        self.T = m["tets"].astype(np.int64)
        self.cav = m["cavity"].astype(np.int64)
        self.surf = m["surf"].astype(np.int64)
        self.half = self.X[:, 1].min() > -1e-9
        self.mat = material
        self.p = params
        Xe = self.X[self.T]
        D = np.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], 2)  # columns
        self.V0 = np.linalg.det(D) / 6.0
        assert np.all(self.V0 > 0)
        Dinv = np.linalg.inv(D)  # rows: dlambda_i/dX
        dN = np.zeros((len(self.T), 4, 3))
        dN[:, 1:, :] = Dinv
        dN[:, 0, :] = -Dinv.sum(1)
        self.dN = dN
        n = len(self.X)
        self.ndof = 3 * n
        # boundary conditions
        fixed = np.zeros((n, 3), bool)
        fixed[self.X[:, 0] <= params["clamp_length"] + 1e-9, :] = True
        if self.half:
            fixed[np.abs(self.X[:, 1]) < 1e-9, 1] = True
        self.free = np.nonzero(~fixed.ravel())[0]
        # sparse pattern
        dofs = (3 * self.T[:, :, None] + np.arange(3)[None, None, :]).reshape(-1, 12)
        self.edofs = dofs
        self.rows = np.repeat(dofs, 12, axis=1).ravel()
        self.cols = np.tile(dofs, (1, 12)).ravel()
        # gravity (body force, -z), density in kg/mm^3 -> N: rho*V*g(mm/s^2)*1e-3
        self.fg = np.zeros(self.ndof)
        if gravity and density > 0:
            w = density * 9810.0 * 1e-3  # N/mm^3  (kg/mm^3 * mm/s^2 = kg mm/s^2 /mm^3 = mN/mm^3)
            nodal = np.zeros(n)
            np.add.at(nodal, self.T.ravel(), np.repeat(self.V0 / 4.0, 4))
            self.fg[2::3] = -w * nodal
        # markers
        mz = params["marker_z"]; yW = params["width_W"] / 2
        self.marker_x = list(params["marker_x"])
        pts = np.array([[x, yW, mz] for x in self.marker_x])
        self.markers = locate_points(pts, self.X, self.T)
        self.ia = self.marker_x.index(params["angle_markers"][0])
        self.ib = self.marker_x.index(params["angle_markers"][1])

    # --- kinematics
    def F_of(self, x):
        return np.einsum("eai,eaj->eij", x[self.T], self.dN)

    def internal(self, x, with_K=False):
        F = self.F_of(x)
        if np.any(np.linalg.det(F) <= 0):
            return None, None
        P = self.mat.P(F)
        fe = np.einsum("e,eij,eaj->eai", self.V0, P, self.dN).reshape(-1, 12)
        fint = np.zeros(self.ndof)
        np.add.at(fint, self.edofs.ravel(), fe.ravel())
        K = None
        if with_K:
            A = self.mat.tangent(F)
            Ke = np.einsum("e,eaj,eijkl,ebl->eaibk", self.V0, self.dN, A, self.dN).reshape(-1, 144)
            K = sp.csr_matrix((Ke.ravel(), (self.rows, self.cols)), shape=(self.ndof, self.ndof))
            K = 0.5 * (K + K.T)
        return fint, K

    def pressure_force(self, x, p):
        v = x[self.cav]
        an = 0.5 * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])  # area * outward normal (into solid)
        f = np.zeros((len(x), 3))
        for k in range(3):
            np.add.at(f, self.cav[:, k], p * an / 3.0)
        return f.ravel()

    def pressure_stiffness(self, x, p):
        """d f_pressure / d x  (follower-load stiffness), sparse ndof x ndof."""
        v = x[self.cav]
        def skew(a):
            Z = np.zeros(a.shape[:-1] + (3, 3))
            Z[..., 0, 1] = -a[..., 2]; Z[..., 0, 2] = a[..., 1]
            Z[..., 1, 0] = a[..., 2];  Z[..., 1, 2] = -a[..., 0]
            Z[..., 2, 0] = -a[..., 1]; Z[..., 2, 1] = a[..., 0]
            return Z
        dn = [skew(v[:, 2] - v[:, 1]), skew(v[:, 0] - v[:, 2]), skew(v[:, 1] - v[:, 0])]  # dn/dx_j
        rows, cols, vals = [], [], []
        for k in range(3):          # receiving node
            for j in range(3):      # differentiated node
                B = (p / 6.0) * dn[j]          # (nt,3,3)
                rk = 3 * self.cav[:, k][:, None, None] + np.arange(3)[None, :, None]
                cj = 3 * self.cav[:, j][:, None, None] + np.arange(3)[None, None, :]
                rows.append(np.broadcast_to(rk, B.shape).ravel()); cols.append(np.broadcast_to(cj, B.shape).ravel())
                vals.append(B.ravel())
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(self.ndof, self.ndof))

    def tangent(self, x, p):
        _, K = self.internal(x, with_K=True)
        Kt = (K - self.pressure_stiffness(x, p)).tocsc()
        return spla.splu(Kt[self.free][:, self.free], permc_spec="COLAMD")

    def cavity_volume(self, x):
        v = x[self.cav]
        vol = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0
        return vol  # (half model: open on y=0 -> use only for relative change)

    def marker_pos(self, x):
        return np.array([(w[:, None] * x[self.T[k]]).sum(0) for k, w in self.markers])

    def angle(self, x):
        m0 = self.marker_pos(self.X); m = self.marker_pos(x)
        t0 = m0[self.ib] - m0[self.ia]; t = m[self.ib] - m[self.ia]
        # signed angle in x-z plane (positive = bending towards -z, i.e. towards the base side)
        a0 = np.arctan2(t0[2], t0[0]); a = np.arctan2(t[2], t[0])
        return np.degrees(a0 - a)

    def strains(self, x):
        F = self.F_of(x)
        C = np.einsum("nki,nkj->nij", F, F)
        ev = np.linalg.eigvalsh(C)
        lam = np.sqrt(np.clip(ev, 1e-12, None))
        return np.log(lam[:, -1]), lam  # max principal logarithmic strain

    # --- solver
    def solve(self, pressures, tol=1e-7, maxit=40, verbose=True, save_at=()):
        x = self.X.copy()
        out, snaps = [], {}
        free = self.free
        m0 = self.marker_pos(self.X)
        p_prev, p_old, x_old = 0.0, 0.0, None
        for step, p in enumerate(pressures):
            t0 = time.time()
            x_conv_prev = x.copy()
            fext = self.pressure_force(x, p) + self.fg
            fint, _ = self.internal(x)
            r = fext - fint
            ref = max(np.linalg.norm(fext[free]), np.linalg.norm(fint[free]), 1e-12)
            # secant predictor (extrapolate the displacement increment of the previous step)
            if x_old is not None and p_prev > 0 and (p - p_prev) * (p_prev - p_old) > 0:
                xt = x + (x - x_old) * (p - p_prev) / max(p_prev - p_old, 1e-300)
                fi, _ = self.internal(xt)
                if fi is not None:
                    rt = self.pressure_force(xt, p) + self.fg - fi
                    if np.linalg.norm(rt[free]) < np.linalg.norm(r[free]):
                        x_old_tmp = x
                        x, r = xt, rt
            # predictor tangent consistent with the last equilibrium state (x, p_prev):
            # K_int(x) already contains the initial-stress stiffness balancing p_prev
            lu = self.tangent(x, p_prev)
            it, conv, nfact = 0, False, 1
            last_norm = np.linalg.norm(r[free])
            while it < maxit:
                du = np.zeros(self.ndof)
                du[free] = lu.solve(r[free])
                # full Newton step; halve only if elements invert or residual explodes
                s, accepted = 1.0, False
                while s > 1e-3:
                    xt = x + s * du.reshape(-1, 3)
                    fi, _ = self.internal(xt)
                    if fi is not None:
                        rt = self.pressure_force(xt, p) + self.fg - fi
                        nt = np.linalg.norm(rt[free])
                        if nt < getattr(self, 'ls_factor', 1e3) * last_norm:
                            accepted = True
                            break
                    s *= 0.5
                if not accepted:
                    raise RuntimeError(f"line search failed at p={p}")
                x, r, it = xt, rt, it + 1
                rate = nt / max(last_norm, 1e-300)
                last_norm = nt
                if nt / ref < tol:
                    conv = True
                    break
                if rate > 0.05:  # not quadratic -> refresh tangent (full Newton)
                    lu = self.tangent(x, p)
                    nfact += 1
            if not conv:
                raise RuntimeError(f"no convergence at p={p} (res {last_norm/ref:.2e})")
            if hasattr(self.mat, "commit"):          # history-dependent material (plasticity)
                Fc = self.F_of(x); self.mat.commit(Fc.reshape(-1, 3, 3))
                if hasattr(self, "on_commit"):
                    self.on_commit(p, x)
            x_old, p_old, p_prev = x_conv_prev, p_prev, p
            th = self.angle(x)
            emax, _ = self.strains(x)
            m = self.marker_pos(x)
            rec = dict(p=p, theta=th, tip_dx=m[-1, 0] - m0[-1, 0], tip_dz=m[-1, 2] - m0[-1, 2],
                       eps_max=float(emax.max()), iters=it, nfact=nfact, cav_vol=self.cavity_volume(x),
                       markers=m.copy())
            out.append(rec)
            if step in save_at or p in save_at:
                snaps[float(p)] = x.copy()
            if verbose:
                print(f"  p={p:9.4g}  theta={th:8.3f} deg  eps_max={emax.max():.3f}  it={it} fact={nfact}  {time.time()-t0:.1f}s", flush=True)
        return out, snaps, x


def material_from_json(path):
    d = json.load(open(path))
    m = d["mooney_rivlin"]
    return MooneyRivlin(m["C10_MPa"], m["C01_MPa"], m["K_MPa"]), d


def write_results_csv(path, out, marker_x, pressure_scale, header_note):
    with open(path, "w") as f:
        f.write(f"# {header_note}\n")
        cols = ["pressure_kPa", "theta_deg", "tip_dx_mm", "tip_dz_mm", "eps_max_log"]
        for xm in marker_x:
            cols += [f"m{xm:g}_x", f"m{xm:g}_z"]
        f.write(",".join(cols) + "\n")
        for r in out:
            row = [r["p"] * pressure_scale, r["theta"], r["tip_dx"], r["tip_dz"], r["eps_max"]]
            for mm in r["markers"]:
                row += [mm[0], mm[2]]
            f.write(",".join(f"{v:.6g}" for v in row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default=os.path.join(ROOT, "mesh", "finger_half_h1p5.npz"))
    ap.add_argument("--params", default=os.path.join(ROOT, "design", "params.json"))
    ap.add_argument("--material", default=os.path.join(ROOT, "material", "material.json"))
    ap.add_argument("--normalized", action="store_true",
                    help="dimensionless run: mu0 = 1, pressures given as p/mu0")
    ap.add_argument("--ratio", type=float, default=None, help="C01/C10 (normalized runs)")
    ap.add_argument("--nu", type=float, default=None, help="initial Poisson ratio (normalized runs)")
    ap.add_argument("--pmax", type=float, default=60.0, help="kPa, or p/mu0 if --normalized")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--gravity", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "reference_results.csv"))
    ap.add_argument("--vtk", action="store_true", help="write deformed VTK at every step")
    a = ap.parse_args()
    params = json.load(open(a.params))
    if a.normalized:
        r = 0.25 if a.ratio is None else a.ratio
        nu = 0.45 if a.nu is None else a.nu
        mu0 = 1.0
        C10 = mu0 / 2 / (1 + r); C01 = r * C10
        K = mu0 * 2 * (1 + nu) / (3 * (1 - 2 * nu))
        mat = MooneyRivlin(C10, C01, K); density = 0.0
        scale = 1.0; note = f"NORMALIZED run: pressure column = p/mu0 ; C01/C10={r}, nu0={nu}"
        pressures = np.linspace(0, a.pmax, a.steps + 1)[1:]
    else:
        mat, md = material_from_json(a.material)
        density = md.get("density_kg_per_mm3", 0.0)
        scale = 1000.0  # MPa -> kPa
        note = f"Reference FE solver ; C10={mat.C10} MPa C01={mat.C01} MPa K={mat.K} MPa ; source={md.get('source','')}"
        pressures = np.linspace(0, a.pmax / 1000.0, a.steps + 1)[1:]
    model = FingerModel(a.mesh, params, mat, gravity=a.gravity, density=density)
    print(f"mesh {os.path.basename(a.mesh)}: {len(model.X)} nodes, {len(model.T)} tets, free dofs {len(model.free)}")
    t = time.time()
    out, snaps, x = model.solve(pressures, save_at=set(range(len(pressures))))
    print(f"done in {time.time()-t:.1f}s")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    write_results_csv(a.out, out, model.marker_x, scale, note)
    np.savez_compressed(os.path.splitext(a.out)[0] + "_fields.npz", X=model.X, T=model.T,
                        p=np.array(sorted(snaps)), x=np.array([snaps[k] for k in sorted(snaps)]))
    if a.vtk:
        vdir = os.path.splitext(a.out)[0] + "_vtk"; os.makedirs(vdir, exist_ok=True)
        for p, xs in snaps.items():
            e, _ = model.strains(xs)
            write_vtk_tets(os.path.join(vdir, f"deformed_p{p*scale:.4g}.vtk"), xs, model.T,
                           cell_data={"max_principal_log_strain": e}, point_data={"displacement": xs - model.X})
    print("wrote", a.out)


if __name__ == "__main__":
    main()
