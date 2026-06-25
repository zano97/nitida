"""
Generate synthetic challenging Raman datasets + publication-quality figures
for the RamanLab Pro paper. Uses the same algorithms the program uses
(SciPy, lmfit, scikit-learn) so the figures are representative of the tool.
"""
from __future__ import annotations
import os, time, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from scipy.signal import find_peaks
from scipy.sparse import diags, eye as speye
from scipy.sparse.linalg import spsolve
from scipy.optimize import curve_fit

from lmfit import Model
from lmfit.models import PseudoVoigtModel, LinearModel

from sklearn.decomposition import PCA, NMF
from sklearn.cluster import KMeans

np.random.seed(42)

# ---------- I/O ----------
DS_DIR  = "/sessions/blissful-nice-dijkstra/paper/datasets"
FIG_DIR = "/sessions/blissful-nice-dijkstra/paper/figures"
os.makedirs(DS_DIR,  exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# =========================================================================
# Utility functions (peak shapes, backgrounds) — same as in RamanLab Pro
# =========================================================================
def pseudo_voigt(x, amp, cen, fwhm, eta):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gauss = np.exp(-((x - cen) ** 2) / (2 * sigma ** 2))
    lor   = 1.0 / (1 + ((x - cen) / (fwhm / 2)) ** 2)
    return amp * (eta * lor + (1 - eta) * gauss)

def lorentzian(x, amp, cen, hwhm):
    return amp * hwhm ** 2 / ((x - cen) ** 2 + hwhm ** 2)


def arpls(y, lam=1e5, ratio=0.001, n_iter=50):
    """Asymmetrically reweighted penalized least squares baseline."""
    N = len(y)
    D = diags([1, -2, 1], [0, 1, 2], shape=(N - 2, N))
    H = lam * D.T @ D
    w = np.ones(N)
    for _ in range(n_iter):
        W = diags(w, 0)
        z = spsolve(W + H, w * y)
        d = y - z
        dn = d[d < 0]
        if dn.size == 0:
            break
        m, s = np.mean(dn), np.std(dn)
        wnew = 1.0 / (1 + np.exp(2 * (d - (2 * s - m)) / s))
        if np.linalg.norm(w - wnew) / np.linalg.norm(w) < ratio:
            w = wnew
            break
        w = wnew
    return z


def snip_baseline(y, iterations=50):
    """Statistics-sensitive non-linear iterative peak-clipping (SNIP) — vectorised."""
    yy = np.log(np.log(np.sqrt(np.maximum(y - y.min() + 1, 1)) + 1) + 1)
    z = yy.copy()
    N = len(z)
    for p in range(1, iterations + 1):
        left  = z[:-2*p]
        right = z[2*p:]
        avg   = 0.5 * (left + right)
        z[p:N-p] = np.minimum(z[p:N-p], avg)
    back = (np.exp(np.exp(z) - 1) - 1) ** 2 + y.min() - 1
    return back


def poly_baseline(x, y, deg=5):
    coeffs = np.polyfit(x, y, deg)
    return np.polyval(coeffs, x)


def remove_cosmic_rays(y, threshold=5.0, window=7):
    """Median-filter-based cosmic ray removal."""
    from scipy.signal import medfilt
    yf = medfilt(y, kernel_size=window)
    dev = y - yf
    mad = np.median(np.abs(dev - np.median(dev))) + 1e-12
    spikes = np.abs(dev) > threshold * mad
    out = y.copy()
    out[spikes] = yf[spikes]
    return out, spikes


# =========================================================================
# DATASET 1 — Multi-layer graphene: D, G, D', 2D, with fluorescence + CRs
# =========================================================================
def make_dataset_graphene():
    """Realistic multilayer graphene with heavy fluorescence and cosmic rays."""
    x = np.linspace(1100, 3000, 1800)
    # peaks: D ~1350, G ~1582, D' ~1620 (shoulder on G), 2D asymmetric around 2690
    y = (
        pseudo_voigt(x, 320, 1350, 45, 0.7)   # D
      + pseudo_voigt(x, 880, 1582, 18, 0.9)   # G
      + pseudo_voigt(x, 140, 1620, 22, 0.85)  # D' shoulder
      + pseudo_voigt(x, 420, 2685, 55, 0.6)   # 2D1
      + pseudo_voigt(x, 280, 2710, 48, 0.6)   # 2D2 (bilayer split)
    )
    # strong fluorescence background (exponential + polynomial)
    fluo = 900 * np.exp(-(x - 1100) / 1100) + 350 + 0.08 * (x - 1500)
    y_clean = y + fluo
    # noise
    y_noisy = y_clean + np.random.normal(0, 4, size=x.size)
    # cosmic ray spikes (3 narrow spikes)
    for pos, amp in [(1780, 1500), (2300, 2200), (2520, 1800)]:
        idx = np.argmin(np.abs(x - pos))
        y_noisy[idx:idx+2] += amp
    return x, y_noisy


# =========================================================================
# DATASET 2 — MoS2 monolayer: E2g and A1g ~19 cm-1 apart (very overlapped)
# =========================================================================
def make_dataset_mos2():
    x = np.linspace(350, 450, 800)
    y = (
        lorentzian(x, 800, 384.2, 2.1)   # E2g
      + lorentzian(x, 720, 403.8, 2.6)   # A1g
      + lorentzian(x,  35, 395.0, 6.0)   # weak disorder mode
    )
    bg = 30 + 0.04 * (x - 350)
    y_clean = y + bg
    return x, y_clean + np.random.normal(0, 3, size=x.size)


# =========================================================================
# DATASET 3 — Calcite + Aragonite mixture (many overlapping peaks)
# =========================================================================
def make_dataset_caco3_mixture():
    x = np.linspace(100, 1200, 1200)
    # calcite: 156 (lattice), 282 (lattice), 712 (in-plane bending), 1086 (sym stretch)
    calcite = (
        pseudo_voigt(x, 280, 156, 6, 0.6)
      + pseudo_voigt(x, 450, 282, 7, 0.6)
      + pseudo_voigt(x, 600, 712, 5, 0.6)
      + pseudo_voigt(x, 1400, 1086, 4, 0.8)
    )
    # aragonite: 153, 180-208 doublet, 704, 1085 (slightly shifted)
    aragonite = (
        pseudo_voigt(x, 300, 153, 6, 0.6)
      + pseudo_voigt(x, 260, 180, 6, 0.6)
      + pseudo_voigt(x, 240, 208, 6, 0.6)
      + pseudo_voigt(x, 500, 704, 6, 0.6)
      + pseudo_voigt(x, 1200, 1085, 5, 0.8)
    )
    # 60% calcite / 40% aragonite
    y_clean = 0.6 * calcite + 0.4 * aragonite
    # fluorescence + polynomial background
    bg = 80 + 0.25 * (x - 100) - 1.2e-4 * (x - 600) ** 2 + 40 * np.exp(-(x - 200) / 200)
    y = y_clean + bg + np.random.normal(0, 3, size=x.size)
    return x, y, calcite, aragonite


# =========================================================================
# DATASET 4 — 2D map: graphene oxide with spatial gradient of defects
# =========================================================================
def make_dataset_map_go(nx=30, ny=30, nw=900, seed=7, with_noise=True):
    rng = np.random.default_rng(seed)
    x = np.linspace(1000, 1800, nw)
    # spatial gradient: left = pristine, right = highly defective
    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, 1, ny)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    # radial hotspot of amorphization
    R = np.sqrt((XX - 0.7) ** 2 + (YY - 0.55) ** 2)
    defect = 0.25 + 0.9 * XX + 0.6 * np.exp(-(R / 0.18) ** 2)
    # I_D amplitude scales with defect density
    ID = 450 * defect
    IG = 900 * (1 - 0.2 * defect)            # G slightly suppressed
    pos_G = 1582 + 6 * defect                 # G shifts up with disorder
    w_D  = 40 + 30 * defect
    w_G  = 15 + 8 * defect

    spectra = np.zeros((ny, nx, nw), dtype=np.float32)
    for i in range(ny):
        for j in range(nx):
            s = (
                pseudo_voigt(x, ID[i, j],     1350, w_D[i, j], 0.7)
              + pseudo_voigt(x, IG[i, j],    pos_G[i, j], w_G[i, j], 0.9)
              + pseudo_voigt(x, 0.3 * ID[i, j], 1620, 20, 0.85)  # D'
            )
            # fluorescence that drifts across the map
            bg = 300 + 200 * YY[i, j] + 0.05 * (x - 1000) + 70 * np.exp(-(x - 1050) / 200)
            if with_noise:
                noise = rng.normal(0, 3.5, size=nw)
            else:
                noise = 0
            spectra[i, j] = s + bg + noise
    return x, spectra, defect


# =========================================================================
# DATASET 5 — SWCNT: RBM + G+/G- splitting
# =========================================================================
def make_dataset_swcnt():
    x = np.linspace(100, 1700, 1600)
    # RBM around 150-250, G- ~1560 (metallic BWF-like broad), G+ ~1592
    y = (
        pseudo_voigt(x, 180, 175, 8, 0.6)    # RBM
      + pseudo_voigt(x, 220, 214, 7, 0.6)    # RBM 2nd chirality
      + pseudo_voigt(x, 650, 1560, 55, 0.3)  # G- broad (metallic)
      + pseudo_voigt(x, 920, 1592, 14, 0.9)  # G+
      + pseudo_voigt(x, 110, 1345, 45, 0.7)  # small D
    )
    bg = 60 + 0.03 * (x - 100) + 30 * np.exp(-(x - 100) / 500)
    return x, y + bg + np.random.normal(0, 3, size=x.size)


# -------------------------------------------------------------------------
# Generate + save all datasets as CSV
# -------------------------------------------------------------------------
print("Generating datasets ...")

x1, y1 = make_dataset_graphene()
np.savetxt(f"{DS_DIR}/01_graphene_multilayer.csv",
           np.column_stack([x1, y1]),
           header="raman_shift_cm-1,intensity", delimiter=",", comments="")

x2, y2 = make_dataset_mos2()
np.savetxt(f"{DS_DIR}/02_mos2_monolayer.csv",
           np.column_stack([x2, y2]),
           header="raman_shift_cm-1,intensity", delimiter=",", comments="")

x3, y3, calc3, arag3 = make_dataset_caco3_mixture()
np.savetxt(f"{DS_DIR}/03_caco3_calcite_aragonite_mixture.csv",
           np.column_stack([x3, y3]),
           header="raman_shift_cm-1,intensity", delimiter=",", comments="")

x5, y5 = make_dataset_swcnt()
np.savetxt(f"{DS_DIR}/05_swcnt_rbm_G.csv",
           np.column_stack([x5, y5]),
           header="raman_shift_cm-1,intensity", delimiter=",", comments="")

# Map (30x30): save in long format (standard format of the tool)
x4, cube4, defect_map = make_dataset_map_go(nx=30, ny=30, nw=900)
rows = []
for i in range(30):
    for j in range(30):
        for k in range(900):
            rows.append([j, i, x4[k], cube4[i, j, k]])
arr = np.array(rows, dtype=np.float32)
np.savetxt(f"{DS_DIR}/04_graphene_oxide_map_30x30.csv",
           arr, header="x_coord,y_coord,raman_shift,intensity",
           delimiter=",", comments="", fmt="%.4f")

print("Datasets written:", sorted(os.listdir(DS_DIR)))


# =========================================================================
# ANALYSIS + FIGURES
# =========================================================================

# -------- FIG 1 — Pipeline overview on the graphene dataset -------------
def analyse_graphene_plot():
    x, y = x1, y1
    # cosmic ray removal
    y_cr, spikes = remove_cosmic_rays(y, threshold=6.0, window=9)
    # baseline — three methods compared on the same spectrum
    bg_poly = poly_baseline(x, y_cr, deg=7)
    bg_arpls = arpls(y_cr, lam=1e6, ratio=1e-3, n_iter=30)
    bg_snip  = snip_baseline(y_cr, iterations=80)
    y_corr = y_cr - bg_arpls

    # peak fit in the fingerprint region
    mask = (x > 1200) & (x < 1700)
    xf, yf = x[mask], y_corr[mask]
    p1 = PseudoVoigtModel(prefix="D_");   p1.set_param_hint("D_center", value=1350, min=1330, max=1370); p1.set_param_hint("D_sigma",value=25,min=5,max=80)
    p2 = PseudoVoigtModel(prefix="G_");   p2.set_param_hint("G_center", value=1582, min=1570, max=1600); p2.set_param_hint("G_sigma",value=12,min=3,max=30)
    p3 = PseudoVoigtModel(prefix="Dp_");  p3.set_param_hint("Dp_center",value=1620, min=1610, max=1640); p3.set_param_hint("Dp_sigma",value=12,min=3,max=30)
    model = p1 + p2 + p3
    pars  = model.make_params(D_amplitude=5000, G_amplitude=20000, Dp_amplitude=3000)
    res = model.fit(yf, pars, x=xf)

    fig = plt.figure(figsize=(11, 7.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(x, y, color="0.45", lw=0.7, label="raw")
    ax1.scatter(x[spikes], y[spikes], color="crimson", s=18, zorder=5, label="cosmic rays")
    ax1.set_xlabel(r"Raman shift (cm$^{-1}$)"); ax1.set_ylabel("Intensity")
    ax1.set_title("a) Raw spectrum with cosmic-ray spikes")
    ax1.legend(loc="upper right")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(x, y_cr, color="0.2", lw=0.8, label="cleaned")
    ax2.plot(x, bg_poly,  lw=1.2, label="Polynomial (deg 7)")
    ax2.plot(x, bg_arpls, lw=1.2, label="arPLS")
    ax2.plot(x, bg_snip,  lw=1.2, label="SNIP")
    ax2.set_xlabel(r"Raman shift (cm$^{-1}$)"); ax2.set_ylabel("Intensity")
    ax2.set_title("b) Baseline comparison")
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(xf, yf, color="0.2", lw=0.9, label="background-corrected")
    ax3.plot(xf, res.best_fit, color="crimson", lw=1.5, label="Pseudo-Voigt total fit")
    comps = res.eval_components(x=xf)
    colors = ["#1f77b4", "#2ca02c", "#9467bd"]
    for (name, comp), c in zip(comps.items(), colors):
        ax3.fill_between(xf, comp, alpha=0.25, color=c, label=name.rstrip("_"))
    ax3.set_xlabel(r"Raman shift (cm$^{-1}$)"); ax3.set_ylabel("Intensity")
    ax3.set_title(f"c) Multi-peak fit of D / G / D′ — R² = {1 - res.residual.var()/np.var(yf):.4f}")
    ax3.legend(ncol=5, loc="upper right")
    ax3.set_xlim(1250, 1700)

    fig.savefig(f"{FIG_DIR}/fig1_pipeline_graphene.png")
    plt.close(fig)
    return res

fit1 = analyse_graphene_plot()
print("Fig1 done. R2 =", 1 - fit1.residual.var()/np.var(fit1.data))


# -------- FIG 2 — Closely overlapping peaks (MoS2) + mixture (CaCO3) ----
def fig_difficult_peaks():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))

    # MoS2
    x, y = x2, y2
    bg = poly_baseline(x, y, deg=2)
    yc = y - bg
    p1 = PseudoVoigtModel(prefix="E_"); p1.set_param_hint("E_center", value=384, min=380, max=388); p1.set_param_hint("E_sigma", value=1.5, min=0.5, max=5)
    p2 = PseudoVoigtModel(prefix="A_"); p2.set_param_hint("A_center", value=404, min=400, max=408); p2.set_param_hint("A_sigma", value=1.5, min=0.5, max=5)
    m = p1 + p2
    pars = m.make_params(E_amplitude=2000, A_amplitude=2000)
    res = m.fit(yc, pars, x=x)
    comps = res.eval_components(x=x)
    sep = res.params["A_center"].value - res.params["E_center"].value
    axes[0].plot(x, yc, color="0.2", lw=0.8, label="data")
    axes[0].plot(x, res.best_fit, color="crimson", lw=1.4, label="total fit")
    for k, c in zip(comps, ["#1f77b4", "#2ca02c"]):
        axes[0].fill_between(x, comps[k], alpha=0.3, color=c, label=k.rstrip("_"))
    axes[0].set_xlabel(r"Raman shift (cm$^{-1}$)"); axes[0].set_ylabel("Intensity")
    axes[0].set_title(f"a) MoS$_2$ E$_{{2g}}$/A$_{{1g}}$ — Δω = {sep:.2f} cm$^{{-1}}$")
    axes[0].legend()

    # CaCO3 mixture
    x, y, *_ = x3, y3, calc3, arag3
    bg = arpls(y, lam=1e6, ratio=1e-3)
    yc = y - bg
    # fit the strong symmetric stretch region (1070–1100) — calcite 1086 + aragonite 1085
    mask = (x > 600) & (x < 1150)
    xf, yf = x[mask], yc[mask]
    # use 4 peaks: 704 (arag), 712 (calc), 1085 (arag), 1086 (calc)
    names = [("c1", 704, 6), ("c2", 712, 5), ("c3", 1085, 5), ("c4", 1086, 4)]
    model = None
    for n, cen, sig in names:
        m = PseudoVoigtModel(prefix=f"{n}_")
        m.set_param_hint(f"{n}_center", value=cen, min=cen - 4, max=cen + 4)
        m.set_param_hint(f"{n}_sigma",  value=sig, min=1, max=15)
        model = m if model is None else model + m
    pars = model.make_params()
    for n, *_ in names:
        pars[f"{n}_amplitude"].set(value=500, min=0)
    res2 = model.fit(yf, pars, x=xf)
    axes[1].plot(xf, yf, color="0.2", lw=0.8, label="data")
    axes[1].plot(xf, res2.best_fit, color="crimson", lw=1.4, label="total fit")
    comps2 = res2.eval_components(x=xf)
    for (k, v), c in zip(comps2.items(), ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
        axes[1].fill_between(xf, v, alpha=0.3, color=c, label=k.rstrip("_"))
    axes[1].set_xlabel(r"Raman shift (cm$^{-1}$)"); axes[1].set_ylabel("Intensity")
    axes[1].set_title("b) Calcite + Aragonite mixture (4-peak fit)")
    axes[1].legend(ncol=3, fontsize=8)

    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig2_difficult_peaks.png")
    plt.close(fig)

fig_difficult_peaks()
print("Fig2 done.")


# -------- FIG 3 — Spatial map: I_D/I_G ratio + G-band position ----------
def fig_map_analysis():
    nx, ny, nw = 30, 30, 900
    x, cube, true_defect = x4, cube4, defect_map

    ID_map = np.zeros((ny, nx))
    IG_map = np.zeros((ny, nx))
    posG_map = np.zeros((ny, nx))
    R2_map = np.zeros((ny, nx))

    # one lmfit model reused across the whole map
    pD = PseudoVoigtModel(prefix="D_")
    pG = PseudoVoigtModel(prefix="G_")
    pDp = PseudoVoigtModel(prefix="Dp_")
    pD.set_param_hint("D_center", value=1350, min=1330, max=1370)
    pD.set_param_hint("D_sigma",  value=20, min=5, max=60)
    pG.set_param_hint("G_center", value=1585, min=1570, max=1605)
    pG.set_param_hint("G_sigma",  value=10, min=3, max=25)
    pDp.set_param_hint("Dp_center", value=1620, min=1610, max=1640)
    pDp.set_param_hint("Dp_sigma",  value=8, min=3, max=25)
    model = pD + pG + pDp

    t0 = time.time()
    for i in range(ny):
        for j in range(nx):
            s = cube[i, j].astype(np.float64)
            bg = arpls(s, lam=1e6, ratio=1e-3, n_iter=15)
            s_c = s - bg
            pars = model.make_params(D_amplitude=3000, G_amplitude=9000, Dp_amplitude=800)
            try:
                res = model.fit(s_c, pars, x=x)
                ID_map[i, j]   = res.params["D_amplitude"].value
                IG_map[i, j]   = res.params["G_amplitude"].value
                posG_map[i, j] = res.params["G_center"].value
                R2_map[i, j]   = 1 - res.residual.var() / np.var(s_c)
            except Exception:
                ID_map[i, j] = IG_map[i, j] = posG_map[i, j] = R2_map[i, j] = np.nan
    t_map = time.time() - t0
    print(f"30x30 map fit time: {t_map:.1f}s")

    ratio = ID_map / np.maximum(IG_map, 1e-6)

    fig = plt.figure(figsize=(12, 7.5))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.35)

    def heat(ax, data, title, cmap="viridis", unit=""):
        lo, hi = np.nanpercentile(data, [5, 95])
        im = ax.imshow(data, origin="lower", cmap=cmap, vmin=lo, vmax=hi,
                       extent=[0, nx, 0, ny])
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(unit)
        ax.set_title(title); ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")

    heat(fig.add_subplot(gs[0, 0]), true_defect, "a) Ground-truth defect density", "magma")
    heat(fig.add_subplot(gs[0, 1]), ratio,        r"b) Fitted I$_D$/I$_G$ ratio", "inferno")
    heat(fig.add_subplot(gs[0, 2]), posG_map,     r"c) G-band position (cm$^{-1}$)", "plasma", "cm$^{-1}$")

    # profile cut along Y=15 (middle row)
    axp = fig.add_subplot(gs[1, 0])
    y_line = ny // 2
    axp.plot(ratio[y_line], lw=1.5, color="#d62728", label=r"I$_D$/I$_G$")
    axp.plot(true_defect[y_line], lw=1.2, ls="--", color="0.3", label="ground truth")
    axp.set_xlabel("X (px)"); axp.set_ylabel("value")
    axp.set_title(f"d) Horizontal profile cut at Y={y_line}")
    axp.legend()

    # R2 map
    heat(fig.add_subplot(gs[1, 1]), R2_map, r"e) Fit quality R$^2$", "cividis")

    # correlation defect vs ratio
    axc = fig.add_subplot(gs[1, 2])
    axc.scatter(true_defect.ravel(), ratio.ravel(), s=8, alpha=0.5, color="#1f77b4")
    from scipy.stats import pearsonr
    r, _ = pearsonr(true_defect.ravel(), ratio.ravel())
    axc.set_xlabel("ground-truth defect density"); axc.set_ylabel(r"I$_D$/I$_G$")
    axc.set_title(f"f) Recovery: Pearson r = {r:.3f}")
    fig.savefig(f"{FIG_DIR}/fig3_map_analysis.png")
    plt.close(fig)
    return ratio, posG_map, R2_map, cube, t_map

ratio_map, posG_map, R2_map, cube4, t_map_fit = fig_map_analysis()
print("Fig3 done.")


# -------- FIG 4 — Multivariate analysis: PCA, NMF, K-Means ---------------
def fig_mva():
    nx, ny, nw = 30, 30, 900
    X = cube4.reshape(nx * ny, nw).astype(np.float64)
    # baseline-correct every spectrum before MVA
    Xc = np.zeros_like(X)
    for k in range(X.shape[0]):
        Xc[k] = X[k] - arpls(X[k], lam=1e6, ratio=1e-3, n_iter=12)

    # PCA
    pca = PCA(n_components=4, random_state=0)
    scores = pca.fit_transform(Xc)
    # NMF (needs non-negative — shift)
    Xnn = Xc - Xc.min() + 1e-3
    nmf = NMF(n_components=3, init="nndsvda", random_state=0, max_iter=1000)
    W = nmf.fit_transform(Xnn); H = nmf.components_
    # K-Means on PCA scores
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scores[:, :3])
    labels = km.labels_.reshape(ny, nx)

    fig = plt.figure(figsize=(12.5, 7.5))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # PCA scree
    ax = fig.add_subplot(gs[0, 0])
    ev = pca.explained_variance_ratio_
    ax.bar(range(1, 5), ev * 100, color="#1f77b4")
    ax.set_xlabel("component"); ax.set_ylabel("explained variance (%)")
    ax.set_title(f"a) PCA scree (total {ev.sum()*100:.1f}%)")

    # PCA score map (PC1)
    ax = fig.add_subplot(gs[0, 1])
    pc1 = scores[:, 0].reshape(ny, nx)
    lo, hi = np.percentile(pc1, [5, 95])
    im = ax.imshow(pc1, origin="lower", cmap="RdBu_r", vmin=lo, vmax=hi, extent=[0, nx, 0, ny])
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("b) PC1 score map")
    ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")

    # PCA loadings
    ax = fig.add_subplot(gs[0, 2])
    for k in range(3):
        ax.plot(x4, pca.components_[k] + k * 0.1, lw=1.0, label=f"PC{k+1}")
    ax.set_xlabel(r"Raman shift (cm$^{-1}$)"); ax.set_ylabel("loading (offset)")
    ax.set_title("c) First three PCA loadings")
    ax.legend()

    # NMF endmember spectra
    ax = fig.add_subplot(gs[1, 0])
    for k in range(3):
        ax.plot(x4, H[k] + k * H.max() * 0.3, lw=1.0, label=f"NMF {k+1}")
    ax.set_xlabel(r"Raman shift (cm$^{-1}$)"); ax.set_ylabel("endmember (offset)")
    ax.set_title("d) NMF endmember spectra")
    ax.legend()

    # NMF abundance maps (just first endmember)
    ax = fig.add_subplot(gs[1, 1])
    abu = W[:, 0].reshape(ny, nx)
    im = ax.imshow(abu, origin="lower", cmap="magma", extent=[0, nx, 0, ny])
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("e) NMF endmember-1 abundance")
    ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")

    # K-Means label map
    ax = fig.add_subplot(gs[1, 2])
    im = ax.imshow(labels, origin="lower", cmap="tab10", extent=[0, nx, 0, ny])
    plt.colorbar(im, ax=ax, fraction=0.046, ticks=[0, 1, 2])
    ax.set_title("f) K-Means (k=3) cluster map")
    ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)")

    fig.savefig(f"{FIG_DIR}/fig4_mva.png")
    plt.close(fig)
    return pca, W, H, labels

fig_mva()
print("Fig4 done.")


# -------- FIG 5 — Scalability benchmark up to ~22 500 spectra ------------
def benchmark_scalability():
    sizes = [(20, 20), (45, 45), (75, 75), (100, 100), (150, 150)]
    results = []
    for (ny, nx) in sizes:
        x, cube, _ = make_dataset_map_go(nx=nx, ny=ny, nw=600, seed=13, with_noise=True)
        N = nx * ny
        X = cube.reshape(N, 600).astype(np.float64)

        # 1) baseline correction pass
        t0 = time.time()
        Xc = np.empty_like(X)
        for k in range(N):
            Xc[k] = X[k] - arpls(X[k], lam=1e6, ratio=1e-3, n_iter=10)
        t_bg = time.time() - t0

        # 2) 3-peak fit on every spectrum
        pD = PseudoVoigtModel(prefix="D_");  pD.set_param_hint("D_center", value=1350, min=1330, max=1370)
        pG = PseudoVoigtModel(prefix="G_");  pG.set_param_hint("G_center", value=1585, min=1570, max=1605)
        pDp = PseudoVoigtModel(prefix="Dp_"); pDp.set_param_hint("Dp_center", value=1620, min=1610, max=1640)
        model = pD + pG + pDp
        t0 = time.time()
        for k in range(N):
            pars = model.make_params(D_amplitude=3000, G_amplitude=9000, Dp_amplitude=800)
            try:
                model.fit(Xc[k], pars, x=x, method="leastsq", nan_policy="propagate",
                          fit_kws={"maxfev": 200})
            except Exception:
                pass
        t_fit = time.time() - t0

        # 3) PCA + NMF + KMeans
        t0 = time.time()
        PCA(n_components=5, random_state=0).fit(Xc)
        Xnn = Xc - Xc.min() + 1e-3
        NMF(n_components=3, init="nndsvda", random_state=0, max_iter=200).fit(Xnn)
        KMeans(n_clusters=3, n_init=5, random_state=0).fit(Xc)
        t_mva = time.time() - t0

        total = t_bg + t_fit + t_mva
        print(f"  {N:6d} spectra:  bg {t_bg:.1f}s  fit {t_fit:.1f}s  mva {t_mva:.1f}s  total {total:.1f}s")
        results.append(dict(N=N, t_bg=t_bg, t_fit=t_fit, t_mva=t_mva, t_total=total))

    # figure
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [r["N"] for r in results]
    ax.plot(xs, [r["t_bg"] for r in results],   "o-", label="arPLS baseline")
    ax.plot(xs, [r["t_fit"] for r in results],  "s-", label="3-peak Pseudo-Voigt fit")
    ax.plot(xs, [r["t_mva"] for r in results],  "^-", label="PCA+NMF+KMeans")
    ax.plot(xs, [r["t_total"] for r in results], "k--", lw=2, label="total")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of spectra in map")
    ax.set_ylabel("wall-clock time (s)")
    ax.set_title("Scalability: full pipeline on a single CPU core")
    ax.legend()
    fig.savefig(f"{FIG_DIR}/fig5_scalability.png")
    plt.close(fig)

    with open(f"{FIG_DIR}/benchmarks.json", "w") as f:
        json.dump(results, f, indent=2)
    return results

bench = benchmark_scalability()
print("Fig5 done.")


# -------- FIG 6 — SWCNT: low-frequency RBM + G splitting ----------------
def fig_swcnt():
    x, y = x5, y5
    bg = arpls(y, lam=1e6, ratio=1e-3)
    yc = y - bg
    # region 1: RBM
    m1 = (x > 140) & (x < 260)
    # region 2: G band
    m2 = (x > 1500) & (x < 1650)
    mRBM1 = PseudoVoigtModel(prefix="R1_"); mRBM1.set_param_hint("R1_center", value=175, min=160, max=190)
    mRBM2 = PseudoVoigtModel(prefix="R2_"); mRBM2.set_param_hint("R2_center", value=215, min=200, max=230)
    mod_rbm = mRBM1 + mRBM2
    pars = mod_rbm.make_params(R1_amplitude=500, R2_amplitude=500)
    fit_rbm = mod_rbm.fit(yc[m1], pars, x=x[m1])

    mGm = PseudoVoigtModel(prefix="Gm_"); mGm.set_param_hint("Gm_center", value=1560, min=1540, max=1580); mGm.set_param_hint("Gm_sigma", value=25, min=10, max=60)
    mGp = PseudoVoigtModel(prefix="Gp_"); mGp.set_param_hint("Gp_center", value=1592, min=1580, max=1605)
    mod_g = mGm + mGp
    pars = mod_g.make_params(Gm_amplitude=2000, Gp_amplitude=3000)
    fit_g = mod_g.fit(yc[m2], pars, x=x[m2])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].plot(x[m1], yc[m1], color="0.2", lw=0.8, label="data")
    axes[0].plot(x[m1], fit_rbm.best_fit, color="crimson", lw=1.3, label="fit")
    comps = fit_rbm.eval_components(x=x[m1])
    for k, c in zip(comps, ["#1f77b4", "#ff7f0e"]):
        axes[0].fill_between(x[m1], comps[k], alpha=0.3, color=c, label=k.rstrip("_"))
    axes[0].set_xlabel(r"Raman shift (cm$^{-1}$)"); axes[0].set_ylabel("Intensity")
    d1 = 224 / fit_rbm.params["R1_center"].value
    d2 = 224 / fit_rbm.params["R2_center"].value
    axes[0].set_title(f"a) SWCNT RBM — d₁ = {d1:.2f} nm,  d₂ = {d2:.2f} nm")
    axes[0].legend()

    axes[1].plot(x[m2], yc[m2], color="0.2", lw=0.8, label="data")
    axes[1].plot(x[m2], fit_g.best_fit, color="crimson", lw=1.3, label="fit")
    comps = fit_g.eval_components(x=x[m2])
    for k, c in zip(comps, ["#2ca02c", "#9467bd"]):
        axes[1].fill_between(x[m2], comps[k], alpha=0.3, color=c, label=k.rstrip("_"))
    dG = fit_g.params["Gp_center"].value - fit_g.params["Gm_center"].value
    axes[1].set_title(f"b) SWCNT G-band splitting  ΔG = {dG:.1f} cm$^{{-1}}$")
    axes[1].set_xlabel(r"Raman shift (cm$^{-1}$)"); axes[1].set_ylabel("Intensity")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig6_swcnt.png")
    plt.close(fig)

fig_swcnt()
print("Fig6 done.")

print("\nAll artefacts in", DS_DIR, "and", FIG_DIR)
