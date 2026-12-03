"""
Post-processing of the FE results (reference solver) -> paper figures
  fig4_fe_model.png        FE mesh, clamp, cavity, markers
  fig6_sim_response.png    (a) theta vs p/mu0 for three meshes, (b) sensitivity to C01/C10 and nu0
  fig7_deformation.png     (a) side views of deformed shapes, (b) 3-D view coloured by max principal log strain
and results/simulation_summary.json (numbers quoted in the paper).
"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import cm, colors

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, "results", *p)
FIG = lambda n: os.path.join(ROOT, "figures", n)
plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.linewidth": 0.6})
params = json.load(open(os.path.join(ROOT, "design", "params.json")))


def read(path):
    rows = list(csv.DictReader(l for l in open(path) if not l.startswith("#")))
    p = np.r_[0, [float(r["pressure_kPa"]) for r in rows]]
    th = np.r_[0, [float(r["theta_deg"]) for r in rows]]
    e = np.r_[0, [float(r["eps_max_log"]) for r in rows]]
    dz = np.r_[0, [float(r["tip_dz_mm"]) for r in rows]]
    dx = np.r_[0, [float(r["tip_dx_mm"]) for r in rows]]
    return dict(p=p, th=th, e=e, dz=dz, dx=dx)


def view_matrix(elev, azim):
    a, e = np.radians(azim), np.radians(elev)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    return Rx @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) @ Rz


def render(ax, X, tris, values=None, cmap=None, norm=None, elev=20, azim=-60, base_rgb=(0.62, 0.76, 0.93),
           edge=None, lw=0.0, special=None):
    Rm = view_matrix(elev, azim)
    P = X[tris] @ Rm.T
    n = np.cross(X[tris][:, 1] - X[tris][:, 0], X[tris][:, 2] - X[tris][:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    view = Rm.T @ np.array([0, 0, 1.0])
    vis = (n @ view) > 0
    light = np.array([-0.3, -0.8, 0.9]); light /= np.linalg.norm(light)
    sh = 0.55 + 0.45 * np.clip(n @ light, 0, 1)
    if values is not None:
        rgb = cmap(norm(values))[:, :3]
    else:
        rgb = np.tile(base_rgb, (len(tris), 1))
    if special is not None:
        for mask, col in special:
            rgb[mask] = col
    fc = np.c_[rgb * sh[:, None], np.ones(len(tris))]
    order = np.argsort(P[:, :, 2].mean(1))
    order = order[vis[order]]
    pc = PolyCollection(P[order][:, :, :2], facecolors=fc[order], edgecolors=edge if edge else fc[order],
                        linewidths=lw if edge else 0.05)
    ax.add_collection(pc)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(P[:, :, 0].min() - 1, P[:, :, 0].max() + 1); ax.set_ylim(P[:, :, 1].min() - 1, P[:, :, 1].max() + 1)
    return Rm


def mirror(X, T_surf):
    """Full surface from the half model (mirror about y = 0)."""
    Xm = X * np.array([1, -1, 1])
    n = len(X)
    tris = np.r_[T_surf, T_surf[:, [0, 2, 1]] + n]
    return np.r_[X, Xm], tris


def nodal_strain(X, T, x):
    Xe, xe = X[T], x[T]
    D = np.stack([Xe[:, 1] - Xe[:, 0], Xe[:, 2] - Xe[:, 0], Xe[:, 3] - Xe[:, 0]], 2)
    d = np.stack([xe[:, 1] - xe[:, 0], xe[:, 2] - xe[:, 0], xe[:, 3] - xe[:, 0]], 2)
    F = d @ np.linalg.inv(D)
    C = np.einsum("nki,nkj->nij", F, F)
    e = 0.5 * np.log(np.linalg.eigvalsh(C)[:, -1])
    vol = np.abs(np.linalg.det(D)) / 6
    num = np.zeros(len(X)); den = np.zeros(len(X))
    for k in range(4):
        np.add.at(num, T[:, k], e * vol); np.add.at(den, T[:, k], vol)
    return e, num / np.maximum(den, 1e-30)


def main():
    summary = {}
    # ------------------------------------------------------------------ Fig. 4: FE model
    sofa_tag = json.load(open(os.path.join(ROOT, "sofa", "sim_config.json")))["mesh_tag"]
    m = np.load(os.path.join(ROOT, "mesh", f"finger_{sofa_tag}.npz"))
    X, S, C = m["verts"], m["surf"], m["cavity"]
    fig, ax = plt.subplots(figsize=(3.45, 1.75))
    clamp = X[S][:, :, 0].max(1) <= params["clamp_length"] + 1e-9
    Rm = render(ax, X, S, elev=22, azim=-122, edge=(0.15, 0.2, 0.3, 0.55), lw=0.08,
                special=[(clamp, (0.55, 0.55, 0.55))])
    yl = ax.get_ylim(); ax.set_ylim(yl[0] - 4, yl[1] + 12)
    mk = np.array([[x, params["width_W"] / 2, params["marker_z"]] for x in params["angle_markers"]]) @ Rm.T
    ax.plot(mk[:, 0], mk[:, 1], "o", ms=3, mfc="red", mec="k", mew=0.4, zorder=5)
    cl = (np.array([[params["clamp_length"] / 2, params["width_W"] / 2, params["total_height_H"]]]) @ Rm.T)[0]
    ax.annotate("clamped nodes (BoxROI)", xy=(cl[0], cl[1]), xytext=(cl[0] - 14, cl[1] + 9), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.4))
    ax.annotate("markers", xy=(mk[0, 0], mk[0, 1]), xytext=(mk[0, 0] + 12, mk[0, 1] - 5), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.4))
    # inset: cavity surface
    ax2 = fig.add_axes([0.0, 0.50, 0.40, 0.40])
    render(ax2, X, C, elev=22, azim=-122, base_rgb=(0.86, 0.45, 0.42), edge=(0.3, 0.1, 0.1, 0.5), lw=0.05)
    ax2.text(0.5, 1.02, "cavity surface (pressure)", transform=ax2.transAxes, ha="center", fontsize=6.3)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIG("fig4_fe_model.png"), dpi=400); fig.savefig(FIG("fig4_fe_model.pdf"))
    mf = m
    summary["sofa_mesh_" + sofa_tag] = dict(nodes=int(len(mf["verts"])), tets=int(len(mf["tets"])),
                                     cavity_triangles=int(len(mf["cavity"])))
    for tag in ("h2", "h1p5", "h1"):
        f = os.path.join(ROOT, "mesh", f"finger_half_{tag}.npz")
        if os.path.exists(f):
            mm = np.load(f); summary[f"mesh_half_{tag}"] = dict(nodes=int(len(mm["verts"])), tets=int(len(mm["tets"])))

    # ------------------------------------------------------------------ Fig. 6 (simulation part)
    D = {k: read(R(f)) for k, f in [("q2", "q2_h2_n1.csv"), ("q2h3", "q2_h3_base.csv"), ("r0", "q2_h3_r0.csv"),
                                     ("r1", "q2_h3_r1.csv"), ("nu40", "q2_h3_nu0p40.csv"), ("nu49", "q2_h3_nu0p49.csv"),
                                     ("t4", "norm_h1p5_r0p25.csv")] if os.path.exists(R(f))}
    main = D["q2"]
    pmx = main["p"].max()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.9), gridspec_kw=dict(height_ratios=[1.35, 1]))
    a1.plot(main["p"], main["th"], "k-", lw=1.2, label="Q2 hexahedra (converged)")
    if "t4" in D:
        t4 = D["t4"]; k = t4["p"] <= pmx + 1e-12
        a1.plot(t4["p"][k], t4["th"][k], "-.", color="0.45", lw=0.9, label="linear tetrahedra, 2 layers")
    a1b = a1.twinx()
    a1b.plot(main["p"], main["e"], "--", color="#c0392b", lw=1.0)
    a1b.set_ylabel(r"$\varepsilon_{max}$ (Q2)", color="#c0392b", fontsize=6.5)
    a1b.tick_params(axis="y", colors="#c0392b", labelsize=6)
    a1.set_xlabel(r"$p/\mu_0$ (–)"); a1.set_ylabel(r"Bending angle $\theta$ (°)")
    a1.set_xlim(0, pmx); a1.set_ylim(0, None); a1b.set_ylim(0, 0.4); a1.grid(alpha=0.3)
    a1.set_xticks(np.round(np.linspace(0, pmx, 4), 3))
    a1.legend(frameon=False, fontsize=6, loc="lower right")
    a1.set_title("(a) response", fontsize=7, pad=14)
    matf = os.path.join(ROOT, "material", "material.json")
    yck = R("yield_check.json")
    if os.path.exists(matf) and "mu0_MPa" in json.load(open(matf)):
        mt = json.load(open(matf)); mu0p = mt["mu0_MPa"] * 1000.0
        sec = a1.secondary_xaxis("top", functions=(lambda x: x * mu0p, lambda y: y / mu0p))
        sec.set_xlabel(f"p (kPa) for μ0 = {mt['mu0_MPa']:.0f} MPa", fontsize=6, labelpad=1); sec.tick_params(labelsize=5.5)
        if os.path.exists(yck):
            yc = json.load(open(yck))
            pv = np.array([0] + [r["p_over_mu0"] for r in yc]); vv = np.array([0] + [r["vm_max_over_mu0"] for r in yc])
            py = float(np.interp(mt["yield_0p2_MPa"] / mt["mu0_MPa"], vv, pv))
            a1.axvspan(py, pmx, color="#fbe9e7", lw=0, zorder=0); a1.axvline(py, color="#c0392b", lw=0.7, ls=":")
            a1.text(py + 0.0006, 128, "elastic–plastic range\n(σ$_{vM}$ > σ$_{0.2}$ in the walls)", fontsize=5.8, color="#c0392b", va="top")
            summary["first_yield_p_over_mu0"] = py
            summary["first_yield_p_kPa"] = py * mu0p
            summary["first_yield_theta_deg"] = float(np.interp(py, main["p"], main["th"]))
        summary["mu0_MPa"] = mt["mu0_MPa"]

    def rel(d, b):
        pp = d["p"][1:]
        bb = np.interp(pp, b["p"], b["th"])
        return pp, 100 * (d["th"][1:] - bb) / bb
    if "q2h3" in D:
        b = D["q2h3"]
        for key, lab, col, ls in [("q2h3", "mesh h = 3 vs 2 mm", "k", ":"), ("r0", "$C_{01}/C_{10}$ = 0", "#1f5fa8", "-"),
                                  ("r1", "$C_{01}/C_{10}$ = 1", "#c0392b", "-"), ("nu40", r"$\nu_0$ = 0.40", "#2e8b57", "--"),
                                  ("nu49", r"$\nu_0$ = 0.49", "#8e44ad", "--")]:
            if key not in D:
                continue
            pp, rr = rel(D[key], main) if key == "q2h3" else rel(D[key], b)
            a2.plot(pp, rr, ls=ls, color=col, lw=0.9, label=lab, marker="o" if len(pp) < 3 else None, ms=3)
    a2.axhline(0, color="0.5", lw=0.5)
    a2.set_xlabel(r"$p/\mu_0$ (–)"); a2.set_ylabel(r"$\Delta\theta/\theta$ (%)", labelpad=1)
    a2.set_xlim(0, pmx); a2.set_xticks(np.round(np.linspace(0, pmx, 4), 3)); a2.grid(alpha=0.3)
    a2.legend(frameon=False, fontsize=6, loc="lower right", handlelength=1.6, ncol=2)
    a2.set_title("(b) sensitivity of θ at equal p/μ0", fontsize=7)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    fig.savefig(FIG("fig6_sim_response.png"), dpi=400); fig.savefig(FIG("fig6_sim_response.pdf"))

    def at(d, x, key="th"):
        return float(np.interp(x, d["p"], d[key]))
    summary["main_run"] = "q2_h2_n1.csv (Q2 hexahedra, h = 2 mm, 1 element through walls)"
    grid_pts = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03]
    summary["theta_at"] = {f"{x:g}": round(at(main, x), 2) for x in grid_pts if x <= pmx + 1e-12}
    summary["eps_max_at"] = {f"{x:g}": round(at(main, x, "e"), 4) for x in grid_pts if x <= pmx + 1e-12}
    summary["tip_dz_at"] = {f"{x:g}": round(at(main, x, "dz"), 2) for x in grid_pts if x <= pmx + 1e-12}
    summary["tip_dx_at"] = {f"{x:g}": round(at(main, x, "dx"), 2) for x in grid_pts if x <= pmx + 1e-12}
    summary["initial_slope_deg_per_unit"] = float(main["th"][1] / main["p"][1])
    for ang in (45, 90, 135, 180):
        if main["th"].max() >= ang:
            summary[f"p_over_mu0_for_{ang}deg"] = round(float(np.interp(ang, main["th"], main["p"])), 5)
            if "mu0_MPa" in summary:
                summary[f"p_kPa_elastic_for_{ang}deg"] = round(summary[f"p_over_mu0_for_{ang}deg"] * summary["mu0_MPa"] * 1000, 1)
    mot = os.path.join(ROOT, "results", "motion", "frames", "motion.csv")
    if os.path.exists(mot) and "mu0_MPa" in summary:
        import csv as _csv
        fr = list(_csv.DictReader(open(mot)))
        summary["frames"] = [dict(frame=r["frame"], theta_deg=float(r["theta_deg"]), theta_rel_deg=float(r["theta_rel_deg"]),
                                  radius_mm=float(r["radius_mm"]),
                                  p_kPa_elastic_for_theta_rel=float(np.interp(float(r["theta_rel_deg"]), main["th"], main["p"]) * summary["mu0_MPa"] * 1000))
                             for r in fr]
    summary["secant_ratio_last_over_initial"] = float((main["th"][-1] / main["p"][-1]) / summary["initial_slope_deg_per_unit"])
    if "t4" in D:
        summary["t4_2layers_vs_q2_percent"] = {f"{x:g}": round(100 * (at(D["t4"], x) - at(main, x)) / at(main, x), 1)
                                               for x in (0.01, 0.02, 0.03)}
    if "q2h3" in D:
        summary["mesh_h3_vs_h2_percent"] = {f"{x:g}": round(100 * (at(D["q2h3"], x) - at(main, x)) / at(main, x), 2)
                                            for x in (0.01, 0.02, 0.03) if x <= D["q2h3"]["p"].max() + 1e-12}
        summary["sensitivity_percent_vs_base"] = {k: {f"{x:g}": round(100 * (at(D[k], x) - at(D["q2h3"], x)) / at(D["q2h3"], x), 2)
                                                      for x in (0.0015, 0.003, 0.01, 0.02, 0.03) if x <= D[k]["p"].max() + 1e-12}
                                                  for k in ("r0", "r1", "nu40", "nu49") if k in D}
    lm = R("linear_mesh_study.json")
    if os.path.exists(lm):
        summary["linear_mesh_study"] = json.load(open(lm))

    # ------------------------------------------------------------------ Fig. 7: deformation (Q2 fields)
    ff = R("q2_h2_n1_fields.npz")
    if os.path.exists(ff):
        sys.path.insert(0, os.path.join(ROOT, "fe_reference"))
        from fe_q2 import Q2Model
        from fe_solver import MooneyRivlin
        F = np.load(ff); ps, xs = F["p"], F["x"]
        q2 = Q2Model(params, MooneyRivlin(0.4, 0.1, 9.6667), h=2.0, nthin=1)
        Xh = q2.X
        F9, own = q2.exterior_faces9()
        sub = [(0, 3, 4, 1), (1, 4, 5, 2), (3, 6, 7, 4), (4, 7, 8, 5)]  # 2x2 sub-quads of a 9-node face (s,t ordering)
        def subquads(faces):
            return np.concatenate([faces[:, list(sq)] for sq in sub], 0)
        sel = [v for v in (0.01, 0.02, 0.03) if v <= ps.max() + 1e-9]
        idx = [int(np.argmin(abs(ps - v))) for v in sel]
        fig = plt.figure(figsize=(3.45, 3.3))
        a = fig.add_axes([0.0, 0.50, 0.62, 0.48])
        side = np.all(np.abs(Xh[F9][:, :, 1] - params["width_W"] / 2) < 1e-9, axis=1)
        SQ = subquads(F9[side])
        cmap_p = plt.get_cmap("viridis")
        a.add_collection(PolyCollection(Xh[SQ][:, :, [0, 2]], facecolors="none", edgecolors="0.6", linewidths=0.15))
        for k, (i, v) in enumerate(zip(idx, sel)):
            col = cmap_p(0.15 + 0.75 * k / max(1, len(idx) - 1))
            a.add_collection(PolyCollection(xs[i][SQ][:, :, [0, 2]], facecolors=col, edgecolors=col, linewidths=0.1, alpha=0.75))
        a.set_aspect("equal"); a.axis("off")
        allp = np.r_[Xh[:, [0, 2]], xs[idx].reshape(-1, 3)[:, [0, 2]]]
        a.set_xlim(allp[:, 0].min() - 2, allp[:, 0].max() + 2); a.set_ylim(allp[:, 1].min() - 2, allp[:, 1].max() + 2)
        handles = [plt.Line2D([], [], color="0.6", lw=2, label="$p$ = 0")] + \
                  [plt.Line2D([], [], color=cmap_p(0.15 + 0.75 * k / max(1, len(idx) - 1)), lw=3,
                              label=f"$p/\\mu_0$ = {v:g} (θ = {np.interp(v, main['p'], main['th']):.0f}°)") for k, v in enumerate(sel)]
        a.legend(handles=handles, frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5))
        a.text(0.0, 0.97, "(a)", transform=a.transAxes, fontsize=7)
        # (b) 3-D view coloured by element max principal log strain, full model by mirroring
        ib = int(np.argmin(abs(ps - (0.02 if ps.max() >= 0.02 else ps.max()))))
        emax_el, _ = q2.strains(xs[ib])
        SQall = subquads(F9)
        _, eg_all = q2.strains(xs[ib])                       # (ne, 27 Gauss points)
        num = np.zeros(len(Xh)); den = np.zeros(len(Xh))
        # Gauss-point values extrapolated crudely: element mean of the 27 points, averaged at the nodes
        em = eg_all.mean(1)
        for k_ in range(27):
            np.add.at(num, q2.E[:, k_], em); np.add.at(den, q2.E[:, k_], 1.0)
        enod = num / np.maximum(den, 1)
        vals = enod[SQall].mean(1)
        n = len(Xh)
        Xf = np.r_[xs[ib], xs[ib] * np.array([1, -1, 1])]
        Tf = np.r_[SQall, SQall[:, ::-1] + n]
        vf = np.r_[vals, vals]
        b = fig.add_axes([0.0, 0.0, 0.80, 0.47])
        vmax = float(np.percentile(vf, 99.5)); norm = colors.Normalize(0, vmax); cmap = plt.get_cmap("turbo")
        render(b, Xf, Tf, values=vf, cmap=cmap, norm=norm, elev=12, azim=-30)
        cax = fig.add_axes([0.80, 0.06, 0.03, 0.34])
        cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.ax.tick_params(labelsize=5.5); cb.set_label("max. principal log strain\n(nodal average)", fontsize=5.6)
        fig.text(0.01, 0.47, f"(b) $p/\\mu_0$ = {ps[ib]:g} (θ = {np.interp(ps[ib], main['p'], main['th']):.0f}°)", fontsize=7)
        fig.savefig(FIG("fig7_deformation.png"), dpi=400); fig.savefig(FIG("fig7_deformation.pdf"))
        _, eg = q2.strains(xs[ib])
        k = int(np.argmax(emax_el)); cen = Xh[q2.E[k]].mean(0)
        summary["strain_peak"] = dict(p_over_mu0=float(ps[ib]), eps=float(emax_el[k]),
                                      element_centre_mm=[round(float(c), 2) for c in cen])
        cz = Xh[q2.E].mean(1)
        top = emax_el >= np.percentile(emax_el, 95)
        H, tb, t = params["total_height_H"], params["base_thickness"], params["wall_thickness_t"]
        summary["top5pct_strain_elements"] = dict(
            n=int(top.sum()),
            frac_roof=float((cz[top, 2] > H - t - 1e-6).mean()),
            frac_side_or_end_walls=float(((cz[top, 2] > tb) & (cz[top, 2] <= H - t - 1e-6)).mean()),
            frac_base=float((cz[top, 2] <= tb).mean()),
            frac_last_chamber=float((cz[top, 0] >= params["marker_x"][-2]).mean()))
        # same at last step
        e_last, _ = q2.strains(xs[-1]); summary["eps_max_last_step"] = float(e_last.max())
    json.dump(summary, open(R("simulation_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
