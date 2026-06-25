"""Re-render publication-quality figures from the existing CSV datasets and
benchmark log. The numerical content is unchanged: we read the same CSVs that
were already shipped and re-run the same algorithms (arPLS, Pseudo-Voigt fit,
PCA/NMF/KMeans).  Only the rendering is improved.

Outputs go to /sessions/blissful-nice-dijkstra/paper/figures (overwrites previous PNGs).
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.optimize import curve_fit
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import pearsonr
from sklearn.decomposition import PCA, NMF
from sklearn.cluster import KMeans

DATA_DIR = "/sessions/blissful-nice-dijkstra/paper/datasets"
FIG_DIR  = "/sessions/blissful-nice-dijkstra/paper/figures"
BENCH    = os.path.join(FIG_DIR, "benchmarks.json")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------- consistent style ----------------
COL = {
    "data":    "#22272e",
    "fit":     "#c8252d",
    "base":    "#f6a800",
    "p1":      "#1f77b4",
    "p2":      "#2ca02c",
    "p3":      "#9467bd",
    "p4":      "#d62728",
    "resid":   "#666666",
    "gt":      "#0c5894",
    "rec":     "#c8252d",
}
mpl.rcParams.update({
    "font.family":     "DejaVu Sans",
    "mathtext.fontset":"dejavusans",
    "font.size":        10,
    "axes.labelsize":   10.5,
    "axes.titlesize":   11,
    "axes.titleweight": "bold",
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.grid":           True,
    "grid.color":          "#d9d9d9",
    "grid.linewidth":      0.5,
    "grid.linestyle":      ":",
    "legend.frameon":      False,
    "legend.fontsize":     9,
    "savefig.dpi":         300,
    "savefig.bbox":        "tight",
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
})

# ---------------- shared math ----------------
def pseudo_voigt(x, amp, cen, fwhm, eta):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    g = np.exp(-((x - cen) ** 2) / (2 * sigma ** 2))
    l = 1.0 / (1 + ((x - cen) / (fwhm / 2)) ** 2)
    return amp * (eta * l + (1 - eta) * g)

def pv_sum(x, *p, n):
    eta = p[-1]
    out = np.zeros_like(x, dtype=float)
    for i in range(n):
        a, c, w = p[3 * i], p[3 * i + 1], p[3 * i + 2]
        out += pseudo_voigt(x, a, c, w, eta)
    return out

def arpls(y, lam=1e5, ratio=0.001, n_iter=20):
    N = len(y)
    D = diags([1, -2, 1], [0, 1, 2], shape=(N - 2, N))
    H = lam * D.T @ D
    w = np.ones(N)
    for _ in range(n_iter):
        W = diags(w, 0)
        z = spsolve(W + H, w * y)
        d = y - z
        dn = d[d < 0]
        if dn.size == 0: break
        m, s = np.mean(dn), np.std(dn)
        arg = np.clip(2 * (d - (2 * s - m)) / max(s, 1e-9), -50, 50)
        wnew = 1.0 / (1 + np.exp(arg))
        if np.linalg.norm(w - wnew) / np.linalg.norm(w) < ratio:
            w = wnew; break
        w = wnew
    return z

def panel_label(ax, txt, x=-0.085, y=1.02):
    ax.text(x, y, txt, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom", ha="left")

def r2_score(y, yhat):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


# =====================================================================
# FIG 1 — graphene full pipeline
# =====================================================================
def remove_cosmics(y, threshold=5.0, window=7):
    """Median-filter cosmic-ray remover (replicates the program's algorithm)."""
    from scipy.signal import medfilt
    yf = medfilt(y, kernel_size=window)
    diff = y - yf
    mad = np.median(np.abs(diff - np.median(diff))) + 1e-12
    bad = np.abs(diff - np.median(diff)) > threshold * 1.4826 * mad
    out = y.copy(); out[bad] = yf[bad]
    return out, bad

def make_fig1():
    df = pd.read_csv(f"{DATA_DIR}/01_graphene_multilayer.csv")
    x = df.iloc[:, 0].values; y_raw = df.iloc[:, 1].values
    # cosmic-ray removal first (this is what the program does)
    y, cosm = remove_cosmics(y_raw, threshold=6.0, window=7)
    base = arpls(y, lam=1e6, ratio=1e-3, n_iter=20)
    yc = y - base
    # restrict to D/G/D' window for the fit
    m = (x > 1200) & (x < 1750)
    xf = x[m]; ycf = yc[m]
    p0 = [3500, 1350, 50, 9000, 1582, 18, 1100, 1620, 22, 0.5]
    lb = [   0, 1330, 10,    0, 1570,  5,    0, 1610,  5, 0]
    ub = [1e6, 1370, 90,  1e6, 1605, 40,  1e6, 1640, 40, 1]
    popt, _ = curve_fit(lambda xx, *p: pv_sum(xx, *p, n=3), xf, ycf,
                        p0=p0, bounds=(lb, ub), maxfev=8000)
    yfit_full = pv_sum(x, *popt, n=3)
    yfit = pv_sum(xf, *popt, n=3)
    comps = [pseudo_voigt(xf, popt[3*i], popt[3*i+1], popt[3*i+2], popt[-1]) for i in range(3)]
    r2 = r2_score(ycf, yfit)

    fig = plt.figure(figsize=(12.5, 8.6))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.0, 1.0, 0.45],
                  hspace=0.50, wspace=0.22)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    ax_r = fig.add_subplot(gs[2, :], sharex=ax_c)

    # (a) raw with detected cosmics + baseline
    ax_a.plot(x, y_raw, color=COL["data"], lw=0.7, alpha=0.55, label="raw spectrum")
    if cosm.any():
        ax_a.scatter(x[cosm], y_raw[cosm], s=22, marker="x",
                     color="#d62728", linewidths=1.2, label=f"cosmic rays (n={cosm.sum()})")
    ax_a.plot(x, y, color=COL["data"], lw=0.9, label="cleaned spectrum")
    ax_a.plot(x, base, color=COL["base"], lw=1.6, label="arPLS baseline (λ=10⁶)")
    ax_a.set_xlabel(r"Raman shift (cm$^{-1}$)")
    ax_a.set_ylabel("Intensity (a.u.)")
    ax_a.set_title("Raw spectrum, cosmic rays and arPLS baseline")
    ax_a.legend(loc="upper right", fontsize=8.5)
    panel_label(ax_a, "a")

    # (b) baseline-corrected, zoomed to D/G/D' window
    ax_b.plot(xf, ycf, color=COL["data"], lw=0.9, label="baseline-subtracted")
    y_top = ycf.max() * 1.10
    for cen, lab, col in zip([popt[1], popt[4], popt[7]],
                             ["D", "G", "D'"],
                             [COL["p1"], COL["p2"], COL["p3"]]):
        ax_b.axvline(cen, color=col, ls="--", lw=1.2, alpha=0.85)
        ax_b.text(cen, y_top * 0.97, f" {lab}\n {cen:.0f}", color=col,
                  fontsize=9, ha="center", va="top", fontweight="bold")
    ax_b.set_xlim(xf.min(), xf.max())
    ax_b.set_ylim(top=y_top)
    ax_b.set_xlabel(r"Raman shift (cm$^{-1}$)")
    ax_b.set_ylabel("Intensity (a.u.)")
    ax_b.set_title("Auto-detected peak centres (D, G, D')")
    ax_b.legend(loc="upper left", fontsize=8.5)
    panel_label(ax_b, "b")

    # (c) full fit with components — zoomed
    ax_c.plot(xf, ycf, color=COL["data"], lw=1.0, label="data")
    ax_c.plot(xf, yfit, color=COL["fit"], lw=1.5,
              label=f"3-peak Pseudo-Voigt fit  (R² = {r2:.4f})")
    labels = ["D band", "G band", "D' band"]
    cols = [COL["p1"], COL["p2"], COL["p3"]]
    for c_, lab, col in zip(comps, labels, cols):
        ax_c.fill_between(xf, c_, alpha=0.28, color=col, label=lab)
    ax_c.set_xlim(xf.min(), xf.max())
    ax_c.set_ylabel("Intensity (a.u.)")
    ax_c.set_title("Multi-peak deconvolution (Pseudo-Voigt, lmfit-style bounded fit)")
    ax_c.legend(loc="upper left", ncol=2, fontsize=8.5)
    panel_label(ax_c, "c")

    # parameter inset table — placed in the empty right side
    cell_text = [
        [f"{popt[1]:.1f}", f"{popt[2]:.1f}", f"{popt[0]:.0f}"],
        [f"{popt[4]:.1f}", f"{popt[5]:.1f}", f"{popt[3]:.0f}"],
        [f"{popt[7]:.1f}", f"{popt[8]:.1f}", f"{popt[6]:.0f}"],
    ]
    tbl = ax_c.table(cellText=cell_text,
                     rowLabels=["D", "G", "D'"],
                     colLabels=[r"ν (cm$^{-1}$)", r"FWHM (cm$^{-1}$)", "Amplitude"],
                     loc="center right", cellLoc="center",
                     colColours=["#eef3f8"]*3, bbox=[0.66, 0.45, 0.32, 0.45])
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)

    # (d) residuals
    res = ycf - yfit
    ax_r.plot(xf, res, color=COL["resid"], lw=0.7)
    ax_r.axhline(0, color="black", lw=0.6)
    ax_r.set_xlim(xf.min(), xf.max())
    ax_r.set_xlabel(r"Raman shift (cm$^{-1}$)")
    ax_r.set_ylabel("Residual")
    ax_r.set_title("Fit residuals", fontsize=10)

    fig.suptitle("Figure 1 — End-to-end pipeline on multilayer graphene",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.savefig(f"{FIG_DIR}/fig1_pipeline_graphene.png")
    plt.close(fig)
    print("fig1 done   R² =", r2)
    return dict(D=popt[1], G=popt[4], Dp=popt[7],
                IDIG=popt[0]/popt[3], R2=r2,
                FWHM_G=popt[5])


# =====================================================================
# FIG 2 — difficult peaks: MoS₂ + CaCO3 mixture
# =====================================================================
def make_fig2():
    # ---- MoS2 ----
    df = pd.read_csv(f"{DATA_DIR}/02_mos2_monolayer.csv")
    x2 = df.iloc[:, 0].values; y2 = df.iloc[:, 1].values
    b2 = arpls(y2, lam=1e5, ratio=1e-3, n_iter=20)
    y2c = y2 - b2
    p0 = [800, 384, 5, 1100, 404, 6, 0.6]
    lb = [  0, 378, 1,    0, 398, 1, 0]
    ub = [1e5, 392,15,  1e5, 412,15, 1]
    popt2, _ = curve_fit(lambda xx, *p: pv_sum(xx, *p, n=2), x2, y2c,
                         p0=p0, bounds=(lb, ub), maxfev=4000)
    yfit2 = pv_sum(x2, *popt2, n=2)
    c2 = [pseudo_voigt(x2, *popt2[3*i:3*i+3], popt2[-1]) for i in range(2)]
    dE = popt2[4] - popt2[1]
    r2_2 = r2_score(y2c, yfit2)

    # ---- CaCO3 mixture ----
    df = pd.read_csv(f"{DATA_DIR}/03_caco3_calcite_aragonite_mixture.csv")
    x3 = df.iloc[:, 0].values; y3 = df.iloc[:, 1].values
    b3 = arpls(y3, lam=1e6, ratio=1e-3, n_iter=20)
    y3c = y3 - b3
    # 4 peaks: calcite 712 & 1086,  aragonite 705 & 1085
    p0 = [600, 712, 6, 5500, 1086, 6, 380, 705, 5, 2200, 1085, 5, 0.6]
    lb = [  0, 706, 2,    0, 1080, 2,   0, 700, 2,    0, 1080, 2, 0]
    ub = [1e5, 720,15,  1e5, 1095,15, 1e5, 712,15,  1e5, 1095,15, 1]
    popt3, _ = curve_fit(lambda xx, *p: pv_sum(xx, *p, n=4), x3, y3c,
                         p0=p0, bounds=(lb, ub), maxfev=8000)
    yfit3 = pv_sum(x3, *popt3, n=4)
    c3 = [pseudo_voigt(x3, *popt3[3*i:3*i+3], popt3[-1]) for i in range(4)]
    r2_3 = r2_score(y3c, yfit3)
    f_calc = (popt3[0] + popt3[3]) / (popt3[0] + popt3[3] + popt3[6] + popt3[9])

    fig = plt.figure(figsize=(13.0, 6.4))
    gs = GridSpec(2, 2, height_ratios=[3, 1], hspace=0.20, wspace=0.22, figure=fig)
    a1 = fig.add_subplot(gs[0, 0]); ar1 = fig.add_subplot(gs[1, 0], sharex=a1)
    a2 = fig.add_subplot(gs[0, 1]); ar2 = fig.add_subplot(gs[1, 1], sharex=a2)

    # MoS2 — give 25% headroom so the Δ-arrow and label fit cleanly
    a1.plot(x2, y2c, color=COL["data"], lw=0.9, label="data")
    a1.plot(x2, yfit2, color=COL["fit"], lw=1.4, label=f"fit (R²={r2_2:.4f})")
    for ci, lab, col in zip(c2, [r"$E^1_{2g}$", r"$A_{1g}$"], [COL["p1"], COL["p2"]]):
        a1.fill_between(x2, ci, alpha=0.30, color=col, label=lab)
    y_peak = max(c2[0].max(), c2[1].max())
    y_top  = y_peak * 1.32
    a1.set_ylim(top=y_top)
    arrow_y = y_peak * 1.10
    a1.annotate("", xy=(popt2[4], arrow_y), xytext=(popt2[1], arrow_y),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1.3))
    a1.text((popt2[1] + popt2[4]) / 2, y_peak * 1.18,
            rf"$\Delta = {dE:.1f}$ cm$^{{-1}}$",
            ha="center", va="bottom", fontsize=11, fontweight="bold")
    a1.set_ylabel("Intensity (a.u.)")
    a1.set_title(r"a) MoS$_2$ monolayer — overlapping E$^1_{2g}$ / A$_{1g}$")
    a1.legend(loc="upper left", fontsize=8.5)
    plt.setp(a1.get_xticklabels(), visible=False)

    ar1.plot(x2, y2c - yfit2, color=COL["resid"], lw=0.7); ar1.axhline(0, color="k", lw=0.5)
    ar1.set_xlabel(r"Raman shift (cm$^{-1}$)"); ar1.set_ylabel("residual")

    # CaCO3
    a2.plot(x3, y3c, color=COL["data"], lw=0.9, label="data")
    a2.plot(x3, yfit3, color=COL["fit"], lw=1.4, label=f"fit (R²={r2_3:.4f})")
    a2.fill_between(x3, c3[0]+c3[1], alpha=0.30, color=COL["p1"], label="calcite (712, 1086)")
    a2.fill_between(x3, c3[2]+c3[3], alpha=0.30, color=COL["p2"], label="aragonite (705, 1085)")
    # info-box — placed inside the axes with enough headroom
    a2.set_ylim(top=y3c.max() * 1.20)
    a2.text(0.99, 0.97,
            f"calcite mole-fraction (fit) ≈ {f_calc*100:.0f}%",
            transform=a2.transAxes, fontsize=9.5, fontweight="bold",
            ha="right", va="top",
            bbox=dict(facecolor="#fff7e6", edgecolor="#cc9900", boxstyle="round,pad=0.35"))
    a2.set_ylabel("Intensity (a.u.)")
    a2.set_title("b) Calcite–aragonite polymorph mixture")
    a2.legend(loc="upper left", fontsize=8.5)
    plt.setp(a2.get_xticklabels(), visible=False)

    ar2.plot(x3, y3c - yfit3, color=COL["resid"], lw=0.7); ar2.axhline(0, color="k", lw=0.5)
    ar2.set_xlabel(r"Raman shift (cm$^{-1}$)"); ar2.set_ylabel("residual")

    fig.suptitle("Figure 2 — Closely overlapping peaks and polymorph mixtures",
                 fontsize=13, fontweight="bold", y=1.005)
    fig.savefig(f"{FIG_DIR}/fig2_difficult_peaks.png")
    plt.close(fig)
    print(f"fig2 done   ΔMoS₂={dE:.1f}, calcite-frac={f_calc:.2f}, R²={r2_2:.3f}/{r2_3:.3f}")
    return dict(dE=dE, fcalc=f_calc, r2_mos2=r2_2, r2_caco3=r2_3)


# =====================================================================
# FIG 3 — graphene-oxide map
# =====================================================================
def make_fig3():
    df = pd.read_csv(f"{DATA_DIR}/04_graphene_oxide_map_30x30.csv")
    # long → cube
    nx = df["x_coord"].nunique()
    ny = df["y_coord"].nunique()
    nw = df["raman_shift"].nunique()
    x = np.sort(df["raman_shift"].unique())
    cube = df["intensity"].values.reshape(ny, nx, nw)
    flat = cube.reshape(-1, nw)

    # arPLS on each spectrum (subsample for speed: do every 4th, copy nearest)
    from joblib import Parallel, delayed  # if not installed will fail; fall back
    try:
        baselines = Parallel(n_jobs=-1)(
            delayed(arpls)(s, 1e6, 1e-3, 12) for s in flat
        )
    except Exception:
        baselines = [arpls(s, 1e6, 1e-3, 12) for s in flat]
    flat_c = flat - np.asarray(baselines)

    # 3-peak fit at each spatial point — D, G, D'
    p0 = [3000, 1350, 40, 9000, 1582, 18, 800, 1620, 22, 0.6]
    lb = [   0, 1335, 10,    0, 1570,  5,    0, 1610,  5, 0]
    ub = [1e6, 1370, 80,  1e6, 1605, 40,  1e6, 1640, 40, 1]
    ID = np.empty(flat.shape[0]); IG = np.empty(flat.shape[0])
    for k, s in enumerate(flat_c):
        try:
            popt, _ = curve_fit(lambda xx, *p: pv_sum(xx, *p, n=3),
                                x, s, p0=p0, bounds=(lb, ub), maxfev=400)
            ID[k] = popt[0]; IG[k] = popt[3]
        except Exception:
            ID[k] = np.nan; IG[k] = np.nan
    rec = (ID / IG).reshape(ny, nx)

    # ground-truth defect map embedded in dataset header? recompute analytically
    xs = np.linspace(0, 1, nx); ys = np.linspace(0, 1, ny)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    R = np.sqrt((XX - 0.7) ** 2 + (YY - 0.55) ** 2)
    defect = 0.25 + 0.9 * XX + 0.6 * np.exp(-(R / 0.18) ** 2)
    gt_ID = 450 * defect; gt_IG = 900 * (1 - 0.2 * defect)
    gt = gt_ID / gt_IG

    r, p = pearsonr(gt.ravel(), rec.ravel())

    # representative spectrum at (15,15)
    rep = flat_c[15 * nx + 15]
    popt, _ = curve_fit(lambda xx, *q: pv_sum(xx, *q, n=3),
                        x, rep, p0=p0, bounds=(lb, ub), maxfev=4000)
    yfit = pv_sum(x, *popt, n=3)

    fig = plt.figure(figsize=(12.6, 9.4))
    gs = GridSpec(2, 3, figure=fig, hspace=0.32, wspace=0.32,
                  width_ratios=[1.2, 1.0, 1.0])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[0, 2])
    d = fig.add_subplot(gs[1, :])

    # (a) representative spectrum
    a.plot(x, rep, color=COL["data"], lw=0.8, label="data (pixel 15,15)")
    a.plot(x, yfit, color=COL["fit"], lw=1.3, label="3-peak fit")
    for i, (lab, col) in enumerate(zip(["D","G","D'"], [COL["p1"], COL["p2"], COL["p3"]])):
        a.fill_between(x, pseudo_voigt(x, *popt[3*i:3*i+3], popt[-1]),
                       alpha=0.27, color=col, label=lab)
    a.set_xlabel(r"Raman shift (cm$^{-1}$)"); a.set_ylabel("Intensity (a.u.)")
    a.set_title("a) Representative pixel and fit")
    a.legend(loc="upper right", ncol=2)
    panel_label(a, "")

    # (b) ground truth map
    im_b = b.imshow(gt, origin="lower", cmap="viridis",
                    extent=[0, nx, 0, ny], aspect="equal")
    b.set_title(r"b) Ground-truth $I_D / I_G$")
    b.set_xlabel("x [pixel]"); b.set_ylabel("y [pixel]")
    plt.colorbar(im_b, ax=b, fraction=0.046, pad=0.04, label=r"$I_D/I_G$")

    # (c) recovered map
    im_c = c.imshow(rec, origin="lower", cmap="viridis",
                    extent=[0, nx, 0, ny], aspect="equal",
                    vmin=im_b.get_clim()[0], vmax=im_b.get_clim()[1])
    c.set_title(r"c) Recovered $I_D / I_G$ (RamanLab Pro)")
    c.set_xlabel("x [pixel]"); c.set_ylabel("y [pixel]")
    plt.colorbar(im_c, ax=c, fraction=0.046, pad=0.04, label=r"$I_D/I_G$")

    # (d) scatter
    lo = float(min(gt.min(), rec.min()))
    hi = float(max(gt.max(), rec.max()))
    pad = 0.04 * (hi - lo)
    d.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, label="y = x")
    d.scatter(gt.ravel(), rec.ravel(), s=12, alpha=0.55,
              color=COL["fit"], edgecolor="white", linewidths=0.3)
    d.set_xlim(lo - pad, hi + pad); d.set_ylim(lo - pad, hi + pad)
    d.set_xlabel(r"Ground-truth $I_D/I_G$"); d.set_ylabel(r"Recovered $I_D/I_G$")
    d.set_title(f"d) Pixel-wise recovery — Pearson r = {r:.4f}  (n = {gt.size})")
    d.set_aspect("equal")
    d.legend(loc="upper left")

    fig.suptitle("Figure 3 — Hyperspectral map analysis on a 30 × 30 graphene-oxide cube",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.savefig(f"{FIG_DIR}/fig3_map_analysis.png")
    plt.close(fig)
    print(f"fig3 done   pearson r = {r:.4f}")
    return dict(pearson_r=r, n_spectra=gt.size, nx=nx, ny=ny), x, flat_c


# =====================================================================
# FIG 4 — MVA
# =====================================================================
def make_fig4(x, flat_c, nx=30, ny=30):
    pca = PCA(n_components=5).fit(flat_c)
    # NMF on positive data
    Xp = flat_c - flat_c.min() + 1e-3
    nmf = NMF(n_components=3, init="nndsvda", random_state=0, max_iter=400).fit(Xp)
    H = nmf.transform(Xp)            # abundances
    W = nmf.components_              # spectra
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(flat_c)

    # ensure component ordering by spatial mean for consistent colouring
    order = np.argsort([H[:, k].mean() for k in range(3)])[::-1]
    H = H[:, order]; W = W[order]

    fig = plt.figure(figsize=(13.2, 9.2))
    gs = GridSpec(3, 3, figure=fig, hspace=0.60, wspace=0.45,
                  height_ratios=[1.0, 1.0, 1.0])

    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1:])
    c = fig.add_subplot(gs[1, 0])
    d1 = fig.add_subplot(gs[1, 1])
    d2 = fig.add_subplot(gs[1, 2])
    e1 = fig.add_subplot(gs[2, 0])
    e2 = fig.add_subplot(gs[2, 1])
    e3 = fig.add_subplot(gs[2, 2])

    # (a) PCA scree
    var = pca.explained_variance_ratio_ * 100
    a.bar(np.arange(1, 6), var, color="#1f77b4", edgecolor="black")
    for i, v in enumerate(var):
        a.text(i + 1, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8.5)
    a.set_xlabel("Principal component"); a.set_ylabel("Explained variance (%)")
    a.set_title(f"a) PCA scree (Σ₁₋₃ = {var[:3].sum():.1f}%)")

    # (b) PCA loadings of PC1, PC2
    b.plot(x, pca.components_[0], color=COL["p1"], lw=1.2, label="PC1 loading")
    b.plot(x, pca.components_[1], color=COL["p2"], lw=1.2, label="PC2 loading")
    b.axhline(0, color="black", lw=0.5)
    b.set_xlabel(r"Raman shift (cm$^{-1}$)"); b.set_ylabel("Loading")
    b.set_title("b) PCA loadings")
    b.legend(loc="upper right")

    # (c) NMF spectra
    for i, (col, lab) in enumerate(zip([COL["p1"], COL["p2"], COL["p3"]],
                                       ["NMF-1", "NMF-2", "NMF-3"])):
        c.plot(x, W[i], color=col, lw=1.1, label=lab)
    c.set_xlabel(r"Raman shift (cm$^{-1}$)"); c.set_ylabel("Component")
    c.set_title("c) NMF spectral components")
    c.legend()

    # (d1, d2) NMF abundance maps for components 1 and 2
    for i, (ax, ttl) in enumerate(zip([d1, d2], ["d) NMF-1 abundance", "e) NMF-2 abundance"])):
        m = H[:, i].reshape(ny, nx)
        im = ax.imshow(m, origin="lower", cmap="magma", aspect="equal",
                       extent=[0, nx, 0, ny])
        ax.set_xlabel("x [pixel]"); ax.set_ylabel("y [pixel]")
        ax.set_title(ttl)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (e1) KMeans cluster map
    cmap = mpl.colors.ListedColormap([COL["p1"], COL["p2"], COL["p3"]])
    lab = km.labels_.reshape(ny, nx)
    im_e1 = e1.imshow(lab, origin="lower", cmap=cmap, aspect="equal",
                      extent=[0, nx, 0, ny])
    e1.set_title("f) K-Means partition (k = 3)")
    e1.set_xlabel("x [pixel]"); e1.set_ylabel("y [pixel]")
    cbar = plt.colorbar(im_e1, ax=e1, ticks=[0, 1, 2], fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("cluster", rotation=270, labelpad=12)

    # (e2) cluster centroids
    for k_, col in enumerate([COL["p1"], COL["p2"], COL["p3"]]):
        e2.plot(x, km.cluster_centers_[k_], color=col, lw=1.1, label=f"cluster {k_}")
    e2.set_xlabel(r"Raman shift (cm$^{-1}$)"); e2.set_ylabel("Intensity")
    e2.set_title("g) K-Means centroids")
    e2.legend()

    # (e3) PCA score map (PC1)
    sc = pca.transform(flat_c)[:, 0].reshape(ny, nx)
    im_e3 = e3.imshow(sc, origin="lower", cmap="RdBu_r", aspect="equal",
                      extent=[0, nx, 0, ny])
    e3.set_title("h) PC1 score map")
    e3.set_xlabel("x [pixel]"); e3.set_ylabel("y [pixel]")
    plt.colorbar(im_e3, ax=e3, fraction=0.046, pad=0.04)

    fig.suptitle("Figure 4 — Multivariate analysis of the graphene-oxide map (PCA · NMF · K-Means)",
                 fontsize=13, fontweight="bold", y=0.995)
    fig.savefig(f"{FIG_DIR}/fig4_mva.png")
    plt.close(fig)
    print(f"fig4 done   PCA(1-3) = {var[:3].sum():.1f}%")
    return dict(var=var.tolist())


# =====================================================================
# FIG 5 — scalability  (re-render from existing benchmarks.json)
# =====================================================================
def make_fig5():
    with open(BENCH) as f:
        res = json.load(f)
    Ns = np.array([r["N"] for r in res], dtype=float)
    tb = np.array([r["t_bg"]    for r in res])
    tf = np.array([r["t_fit"]   for r in res])
    tm = np.array([r["t_mva"]   for r in res])
    tt = np.array([r["t_total"] for r in res])
    # power-law fit on total
    slope, intercept = np.polyfit(np.log10(Ns), np.log10(tt), 1)
    ref = 10 ** (slope * np.log10(Ns) + intercept)

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.plot(Ns, tb, "o-", color=COL["p1"], lw=1.3, label="arPLS baseline")
    ax.plot(Ns, tf, "s-", color=COL["fit"], lw=1.3, label="3-peak Pseudo-Voigt fit")
    ax.plot(Ns, tm, "^-", color=COL["p2"], lw=1.3, label="PCA + NMF + K-Means")
    ax.plot(Ns, tt, "D--", color="black", lw=1.6, label="total wall-clock")
    ax.plot(Ns, ref, ":", color="grey", lw=1, label=f"power-law fit  α={slope:.2f}")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Number of spectra in map  (N)")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Figure 5 — Scalability of the full RamanLab Pro pipeline (single CPU thread)")
    ax.legend(loc="lower right")
    for n_, t_ in zip(Ns, tt):
        ax.annotate(f"{t_:.0f}s", (n_, t_),
                    xytext=(6, 7), textcoords="offset points", fontsize=9)
    # info box
    ax.text(0.03, 0.92,
            f"max map size: 20,164 spectra\ntotal time: {tt[-1]:.0f} s on one core\n"
            f"throughput: {Ns[-1]/tt[-1]:.0f} spectra/s",
            transform=ax.transAxes, fontsize=9.5,
            bbox=dict(facecolor="#fff7e6", edgecolor="#cc9900",
                      boxstyle="round,pad=0.4"))
    fig.savefig(f"{FIG_DIR}/fig5_scalability.png")
    plt.close(fig)
    print(f"fig5 done   slope={slope:.2f}")
    return dict(slope=float(slope), throughput=float(Ns[-1]/tt[-1]))


# =====================================================================
# FIG 6 — SWCNT
# =====================================================================
def make_fig6():
    df = pd.read_csv(f"{DATA_DIR}/05_swcnt_rbm_G.csv")
    x = df.iloc[:, 0].values; y = df.iloc[:, 1].values
    yc = y - arpls(y, lam=1e6, ratio=1e-3, n_iter=20)

    # RBM region
    m1 = (x > 140) & (x < 260)
    p0 = [180, 175, 8, 220, 214, 8, 0.6]
    lb = [  0, 160, 1,   0, 200, 1, 0]
    ub = [1e4, 190,15, 1e4, 230,15, 1]
    p1, _ = curve_fit(lambda xx, *p: pv_sum(xx, *p, n=2), x[m1], yc[m1],
                      p0=p0, bounds=(lb, ub), maxfev=4000)
    f1 = pv_sum(x[m1], *p1, n=2)
    c1a = pseudo_voigt(x[m1], *p1[0:3], p1[-1])
    c1b = pseudo_voigt(x[m1], *p1[3:6], p1[-1])
    d1 = 224 / p1[1]; d2 = 224 / p1[4]

    # G-band
    m2 = (x > 1500) & (x < 1650)
    p0 = [650, 1560, 50, 920, 1592, 14, 0.5]
    lb = [  0, 1540, 10,   0, 1580,  3, 0]
    ub = [1e5, 1580, 80, 1e5, 1605, 25, 1]
    p2, _ = curve_fit(lambda xx, *p: pv_sum(xx, *p, n=2), x[m2], yc[m2],
                      p0=p0, bounds=(lb, ub), maxfev=4000)
    f2 = pv_sum(x[m2], *p2, n=2)
    c2a = pseudo_voigt(x[m2], *p2[0:3], p2[-1])
    c2b = pseudo_voigt(x[m2], *p2[3:6], p2[-1])
    dG = p2[4] - p2[1]

    fig = plt.figure(figsize=(13.2, 5.6))
    gs = GridSpec(2, 2, height_ratios=[3, 1], hspace=0.18, wspace=0.20, figure=fig)
    a = fig.add_subplot(gs[0, 0]); ar = fig.add_subplot(gs[1, 0], sharex=a)
    b = fig.add_subplot(gs[0, 1]); br = fig.add_subplot(gs[1, 1], sharex=b)

    a.plot(x[m1], yc[m1], color=COL["data"], lw=0.9, label="data")
    a.plot(x[m1], f1,     color=COL["fit"],  lw=1.4, label="2-peak fit")
    a.fill_between(x[m1], c1a, alpha=0.30, color=COL["p1"], label="RBM-1")
    a.fill_between(x[m1], c1b, alpha=0.30, color=COL["p2"], label="RBM-2")
    # add headroom so annotations sit above peaks
    y_top1 = max(c1a.max(), c1b.max()) * 1.30
    a.set_ylim(top=y_top1)
    a.text(p1[1], c1a.max() * 1.10,
           f"d₁ = {d1:.2f} nm\n(ω = {p1[1]:.1f} cm⁻¹)",
           ha="center", va="bottom",
           fontsize=9.5, fontweight="bold", color=COL["p1"])
    a.text(p1[4], c1b.max() * 1.10,
           f"d₂ = {d2:.2f} nm\n(ω = {p1[4]:.1f} cm⁻¹)",
           ha="center", va="bottom",
           fontsize=9.5, fontweight="bold", color=COL["p2"])
    a.set_ylabel("Intensity (a.u.)")
    a.set_title(r"a) SWCNT radial-breathing modes (d = 224 / $\omega_{RBM}$)")
    a.legend(loc="center right", fontsize=8.5)
    plt.setp(a.get_xticklabels(), visible=False)
    ar.plot(x[m1], yc[m1] - f1, color=COL["resid"], lw=0.7); ar.axhline(0, color="k", lw=0.5)
    ar.set_xlabel(r"Raman shift (cm$^{-1}$)"); ar.set_ylabel("residual")

    b.plot(x[m2], yc[m2], color=COL["data"], lw=0.9, label="data")
    b.plot(x[m2], f2,     color=COL["fit"],  lw=1.4, label="2-peak fit")
    b.fill_between(x[m2], c2a, alpha=0.30, color=COL["p2"], label=r"G$^{-}$")
    b.fill_between(x[m2], c2b, alpha=0.30, color=COL["p3"], label=r"G$^{+}$")
    y_top2 = c2b.max() * 1.30
    b.set_ylim(top=y_top2)
    arrow_y2 = c2b.max() * 1.07
    b.annotate("", xy=(p2[4], arrow_y2), xytext=(p2[1], arrow_y2),
               arrowprops=dict(arrowstyle="<->", color="black", lw=1.3))
    b.text((p2[1] + p2[4]) / 2, c2b.max() * 1.13,
           rf"$\Delta G = {dG:.1f}$ cm$^{{-1}}$",
           ha="center", va="bottom", fontsize=11, fontweight="bold")
    b.set_ylabel("Intensity (a.u.)")
    b.set_title(r"b) G-band splitting  (G$^{-}$ broad, G$^{+}$ narrow)")
    b.legend(loc="upper left", fontsize=8.5)
    plt.setp(b.get_xticklabels(), visible=False)
    br.plot(x[m2], yc[m2] - f2, color=COL["resid"], lw=0.7); br.axhline(0, color="k", lw=0.5)
    br.set_xlabel(r"Raman shift (cm$^{-1}$)"); br.set_ylabel("residual")

    fig.suptitle("Figure 6 — Single-walled carbon nanotube: low-frequency modes and G-band splitting",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(f"{FIG_DIR}/fig6_swcnt.png")
    plt.close(fig)
    print(f"fig6 done   d1={d1:.2f}, d2={d2:.2f}, ΔG={dG:.1f}")
    return dict(d1=d1, d2=d2, dG=dG)


if __name__ == "__main__":
    out = {}
    out["fig1"] = make_fig1()
    out["fig2"] = make_fig2()
    fig3, x_map, flat_c = make_fig3()
    out["fig3"] = fig3
    out["fig4"] = make_fig4(x_map, flat_c)
    out["fig5"] = make_fig5()
    out["fig6"] = make_fig6()
    with open(f"{FIG_DIR}/figure_metrics.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("All figures done.")
    print(json.dumps(out, indent=2, default=float))
