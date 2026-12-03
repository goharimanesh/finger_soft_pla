"""
Post-processing of the SOFA runs -> figures/tables of the conference paper.

    python sofa/postprocess_sofa.py            # all meshes found in results/sofa/<tag>/
    python sofa/postprocess_sofa.py --src results/sofa_equiv --prefix figE --label "quasi-static reference"
    options: --yield-MPa 4.05  (draw / evaluate a yield stress; default: none)

For every mesh tag with results/sofa/<tag>/sofa_results.csv (+ positions/positions_p<p>kPa.txt):
  * bending angle, tip displacement and cavity volume versus pressure,
  * per-tetrahedron deformation gradient -> Cauchy stress of the Mooney-Rivlin law used in SOFA,
    von Mises stress, maximum principal logarithmic strain,
  * onset of yielding if a yield stress is given with --yield-MPa,
  * mesh convergence (theta at 600 kPa relative to the finest mesh).
Outputs: results/sofa/sofa_summary.json, figures/figS1..S3_*.png
"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import cm, colors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis")); sys.path.insert(0, os.path.join(ROOT, "fe_reference"))
from fe_solver import MooneyRivlin
import plot_simulation as PS

CFG = json.load(open(os.path.join(ROOT, "sofa", "sim_config.json")))
PRM = json.load(open(os.path.join(ROOT, "design", "params.json")))
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--src", default=CFG.get("output_dir", "results/sofa"), help="directory with <tag>/sofa_results.csv")
_ap.add_argument("--prefix", default="figS", help="figure file prefix (figures/<prefix>1_..png)")
_ap.add_argument("--label", default="SOFA", help="name of the result source used in figure legends")
_ap.add_argument("--yield-MPa", type=float, default=None, help="yield stress to evaluate/draw (optional)")
_ap.add_argument("--ref-csv", default=None, help="optional reference theta(p) curve (pressure_kPa,theta_deg)")
_ap.add_argument("--ref-label", default="Q2 hexahedra (converged)")
_ap.add_argument("--material", default=CFG.get("material", "material/material.json"))
ARGS = _ap.parse_args()
MAT = json.load(open(os.path.join(ROOT, ARGS.material)))
SIG_Y = ARGS.yield_MPa if ARGS.yield_MPa else np.inf
mr = MAT["mooney_rivlin"]; mat = MooneyRivlin(mr["C10_MPa"], mr["C01_MPa"], mr["K_MPa"])
SDIR = os.path.join(ROOT, ARGS.src)
plt.rcParams.update({"font.family": "serif", "font.size": 7.5})


def read_csv(path):
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith("#")))
    f = lambda k: np.array([float(r[k]) if r.get(k, "") not in ("", "nan") else np.nan for r in rows])
    return dict(p=f("pressure_kPa"), th=f("theta_deg"), dx=f("tip_dx_mm"), dz=f("tip_dz_mm"),
                vol=f("cavity_volume_mm3") if "cavity_volume_mm3" in rows[0] else np.full(len(rows), np.nan))


def tet_fields(X, T, x):
    Xe, xe = X[T], x[T]
    D = np.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], 2)
    d = np.stack([xe[:, 1] - xe[:, 0], xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 0]], 2)
    F = d @ np.linalg.inv(D)
    J = np.linalg.det(F)
    Pk = mat.P(F)
    sig = np.einsum("nij,nkj->nik", Pk, F) / J[:, None, None]
    s = sig - np.einsum("nii->n", sig)[:, None, None] / 3 * np.eye(3)
    vm = np.sqrt(1.5 * np.einsum("nij,nij->n", s, s))
    eps = 0.5 * np.log(np.linalg.eigvalsh(np.einsum("nki,nkj->nij", F, F))[:, -1])
    return vm, eps, np.abs(np.linalg.det(D)) / 6


def cavity_volume(x, C):
    v = x[C]
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)


def main():
    tags = [t for t in CFG.get("mesh_tags_study", [CFG["mesh_tag"]]) if os.path.exists(os.path.join(SDIR, t, "sofa_results.csv"))]
    if not tags:
        raise SystemExit("no SOFA results in " + SDIR + " - run sofa/run_sofa_batch.py --mesh <tag> first")
    out = dict(source=ARGS.label, sigma_y_MPa=(None if np.isinf(SIG_Y) else SIG_Y), mu0_MPa=MAT["mu0_MPa"], meshes={})
    D = {}
    for tag in tags:
        res = read_csv(os.path.join(SDIR, tag, "sofa_results.csv"))
        m = np.load(os.path.join(ROOT, "mesh", f"finger_{tag}.npz"))
        X, T, S_, C = m["verts"], m["tets"], m["surf"], m["cavity"]
        V0 = cavity_volume(X, C)
        lv = []
        for p in res["p"]:
            if p <= 0:
                lv.append(None); continue
            f = os.path.join(SDIR, tag, "positions", f"positions_p{p:g}kPa.txt")
            if not os.path.exists(f):
                lv.append(None); continue
            x = np.loadtxt(f)
            vm, eps, vol = tet_fields(X, T, x)
            lv.append(dict(p=float(p), vm_max=float(vm.max()), vm_p99=float(np.percentile(vm, 99)),
                           frac_yield=float((vol * (vm > SIG_Y)).sum() / vol.sum()), eps_max=float(eps.max()),
                           cav_vol=cavity_volume(x, C), x=x, vm=vm))
        D[tag] = dict(res=res, levels=lv, X=X, T=T, S=S_, V0=V0)
        ok = [l for l in lv if l]
        pv = np.array([0.0] + [l["p"] for l in ok if l["p"] > 0]); vv = np.array([0.0] + [l["vm_max"] for l in ok if l["p"] > 0])
        py = float(np.interp(SIG_Y, vv, pv)) if np.isfinite(SIG_Y) and vv.max() >= SIG_Y else None
        out["meshes"][tag] = dict(nodes=int(len(X)), tets=int(len(T)),
                                  theta_at={f"{p:g}": float(t) for p, t in zip(res["p"], res["th"])},
                                  tip_defl_at={f"{p:g}": float(np.hypot(a, b)) for p, a, b in zip(res["p"], res["dx"], res["dz"])},
                                  vm_p99_at={f"{l['p']:g}": l["vm_p99"] for l in ok},
                                  tip_dz_at={f"{p:g}": float(t) for p, t in zip(res["p"], res["dz"])},
                                  vm_max_at={f"{l['p']:g}": l["vm_max"] for l in ok},
                                  yield_fraction_at={f"{l['p']:g}": l["frac_yield"] for l in ok},
                                  eps_max_at={f"{l['p']:g}": l["eps_max"] for l in ok},
                                  cavity_volume_change_pct_at={f"{l['p']:g}": 100 * (l["cav_vol"] / V0 - 1) for l in ok},
                                  first_yield_p_kPa=py,
                                  first_yield_theta_deg=float(np.interp(py, res["p"], res["th"])) if py else None)
    finest = max(tags, key=lambda t: out["meshes"][t]["nodes"])
    out["finest_mesh"] = finest
    pref = max(D[finest]["res"]["p"])
    thf = float(np.interp(pref, D[finest]["res"]["p"], D[finest]["res"]["th"]))
    out["mesh_convergence_theta_pct_at_pmax"] = {t: 100 * float(np.interp(pref, D[t]["res"]["p"], D[t]["res"]["th"])) / thf for t in tags}

    # ---- Fig S1: theta, tip and cavity volume versus pressure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 2.75))
    sty = {"h2": ("o", ":"), "h2_z0p5": ("s", "--"), "h2_z0p5_n3": ("^", "-")}
    for t in tags:
        r = D[t]["res"]; mk, ls = sty.get(t, ("d", "-"))
        a1.plot(r["p"], r["th"], ls=ls, marker=mk, ms=2.5, lw=1, color="k", label=f"{'SOFA' if ARGS.label == 'SOFA' else 'T4'} {t} ({out['meshes'][t]['nodes']:,} nodes)")
    if ARGS.ref_csv:
        _r = list(csv.DictReader(l for l in open(os.path.join(ROOT, ARGS.ref_csv)) if not l.startswith("#")))
        rr = {k: np.array([float(x[k]) for x in _r]) for k in ("pressure_kPa", "theta_deg")}
        pmx = max(max(D[t]["res"]["p"]) for t in tags)
        pp_ = np.r_[rr["pressure_kPa"][rr["pressure_kPa"] < pmx], pmx]
        a1.plot(pp_, np.interp(pp_, rr["pressure_kPa"], rr["theta_deg"]), color="#2471a3", lw=1.1, label=ARGS.ref_label)
        out["reference_theta_at"] = {f"{p}": float(np.interp(p, rr["pressure_kPa"], rr["theta_deg"])) for p in range(100, 601, 100)}
        out["pct_of_reference_at_pmax"] = {t: 100 * float(np.interp(pref, D[t]["res"]["p"], D[t]["res"]["th"])) / out["reference_theta_at"]["600"] for t in tags}
    py = out["meshes"][finest]["first_yield_p_kPa"]
    if py:
        a1.axvspan(py, pref, color="#fbe9e7", lw=0, zorder=0)
    a1.set_xlabel("Pressure (kPa)"); a1.set_ylabel("Bending angle θ (°)"); a1.grid(alpha=0.3)
    a1.set_title("(a)", fontsize=7)
    lv = [l for l in D[finest]["levels"] if l]
    a2.plot([l["p"] for l in lv], [100 * (l["cav_vol"] / D[finest]["V0"] - 1) for l in lv], "k-o", ms=2.5, lw=1, label="ΔV/V₀ (left)")
    a2b = a2.twinx(); a2b.plot([l["p"] for l in lv], [l["vm_max"] for l in lv], "--", color="#c0392b", lw=1, label="max σvM (right)")
    if np.isfinite(SIG_Y):
        a2b.axhline(SIG_Y, color="#c0392b", lw=0.6, ls=":")
    a2b.set_ylabel("max. von Mises (MPa)", color="#c0392b", fontsize=6.5)
    a2b.tick_params(axis="y", colors="#c0392b", labelsize=6)
    a2.set_xlabel("Pressure (kPa)"); a2.set_ylabel("ΔV/V₀ (%)"); a2.grid(alpha=0.3); a2.set_title("(b)", fontsize=7)
    h1, l1 = a1.get_legend_handles_labels(); h2_, l2 = a2.get_legend_handles_labels(); h3, l3 = a2b.get_legend_handles_labels()
    fig.legend(h1 + h2_ + h3, l1 + l2 + l3, frameon=False, fontsize=5.3, loc="lower center", ncol=2, handlelength=2.2)
    fig.tight_layout(pad=0.3, w_pad=1.2, rect=(0, 0.2, 1, 1)); fig.savefig(os.path.join(ROOT, "figures", f"{ARGS.prefix}1_response.png"), dpi=400)

    # ---- Fig S2: deformed side views (finest mesh)
    X = D[finest]["X"]; S_ = D[finest]["S"]
    side = np.all(np.abs(X[S_][:, :, 1] - PRM["width_W"] / 2) < 1e-9, axis=1)
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    ax.add_collection(PolyCollection(X[S_[side]][:, :, [0, 2]], facecolors="none", edgecolors="0.6", linewidths=0.1))
    sel = [l for l in lv if l["p"] in (200, 400, 600)]
    cmp = plt.get_cmap("viridis")
    allp = [X[:, [0, 2]]]
    for k, l in enumerate(sel):
        col = cmp(0.15 + 0.75 * k / max(1, len(sel) - 1))
        ax.add_collection(PolyCollection(l["x"][S_[side]][:, :, [0, 2]], facecolors=col, edgecolors=col, linewidths=0.05, alpha=0.75))
        allp.append(l["x"][:, [0, 2]])
    A = np.concatenate(allp); ax.set_xlim(A[:, 0].min() - 2, A[:, 0].max() + 2); ax.set_ylim(A[:, 1].min() - 2, A[:, 1].max() + 2)
    ax.set_aspect("equal"); ax.axis("off")
    hs = [plt.Line2D([], [], color="0.6", lw=2, label="p = 0")] + [plt.Line2D([], [], color=cmp(0.15 + 0.75 * k / max(1, len(sel) - 1)), lw=3,
          label=f"p = {l['p'] / 100:g} bar (θ = {np.interp(l['p'], D[finest]['res']['p'], D[finest]['res']['th']):.0f}°)") for k, l in enumerate(sel)]
    ax.legend(handles=hs, frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    fig.savefig(os.path.join(ROOT, "figures", f"{ARGS.prefix}2_deformed.png"), dpi=400, bbox_inches="tight")

    # ---- Fig S3: von Mises stress at the maximum pressure (surface average of adjacent tets)
    lmax = lv[-1]; x = lmax["x"]; vm = lmax["vm"]; T = D[finest]["T"]
    num = np.zeros(len(X)); den = np.zeros(len(X))
    for k in range(4):
        np.add.at(num, T[:, k], vm); np.add.at(den, T[:, k], 1.0)
    vn = num / np.maximum(den, 1)
    vals = vn[S_].mean(1)
    fig = plt.figure(figsize=(3.45, 2.1)); b = fig.add_axes([0, 0, 0.82, 1])
    norm = colors.Normalize(0, float(np.percentile(vals, 99.5))); cmap = plt.get_cmap("turbo")
    PS.render(b, x, S_, values=vals, cmap=cmap, norm=norm, elev=14, azim=-35)
    cax = fig.add_axes([0.83, 0.12, 0.03, 0.7]); cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.ax.tick_params(labelsize=5.5); cb.set_label("von Mises stress (MPa)", fontsize=6)
    if np.isfinite(SIG_Y) and SIG_Y < norm.vmax:
        cb.ax.axhline(SIG_Y, color="w", lw=1)
    fig.text(0.01, 0.92, f"p = {lmax['p'] / 100:g} bar ({ARGS.label}, {finest})", fontsize=6.5)
    fig.savefig(os.path.join(ROOT, "figures", f"{ARGS.prefix}3_stress.png"), dpi=400)
    json.dump(out, open(os.path.join(SDIR, "sofa_summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "meshes"}, indent=2))
    for t in tags:
        mm = out["meshes"][t]
        print(t, "theta(600) =", mm["theta_at"].get("600"), " first yield p =", mm["first_yield_p_kPa"])


if __name__ == "__main__":
    main()
