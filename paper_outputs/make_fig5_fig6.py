"""Standalone script to finish fig5 (scalability) and fig6 (SWCNT)."""
from __future__ import annotations
import os, time, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.optimize import curve_fit
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from sklearn.decomposition import PCA, NMF
from sklearn.cluster import KMeans
from lmfit.models import PseudoVoigtModel

np.random.seed(42)
FIG_DIR = "/sessions/blissful-nice-dijkstra/paper/figures"
os.makedirs(FIG_DIR, exist_ok=True)
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})

def pseudo_voigt(x, amp, cen, fwhm, eta):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    gauss = np.exp(-((x - cen) ** 2) / (2 * sigma ** 2))
    lor   = 1.0 / (1 + ((x - cen) / (fwhm / 2)) ** 2)
    return amp * (eta * lor + (1 - eta) * gauss)

def arpls(y, lam=1e5, ratio=0.001, n_iter=12):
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
        # guard against overflow
        arg = np.clip(2 * (d - (2 * s - m)) / max(s, 1e-9), -50, 50)
        wnew = 1.0 / (1 + np.exp(arg))
        if np.linalg.norm(w - wnew) / np.linalg.norm(w) < ratio:
            w = wnew; break
        w = wnew
    return z

def pv_triple(x, A1, c1, w1, A2, c2, w2, A3, c3, w3, eta):
    return (pseudo_voigt(x, A1, c1, w1, eta)
          + pseudo_voigt(x, A2, c2, w2, eta)
          + pseudo_voigt(x, A3, c3, w3, eta))


# ----------------- FIG 5 — SCALABILITY -----------------------------------
def make_map(nx, ny, nw, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(1000, 1800, nw)
    xs = np.linspace(0, 1, nx); ys = np.linspace(0, 1, ny)
    XX, YY = np.meshgrid(xs, ys, indexing="xy")
    R = np.sqrt((XX - 0.7) ** 2 + (YY - 0.55) ** 2)
    defect = 0.25 + 0.9 * XX + 0.6 * np.exp(-(R / 0.18) ** 2)
    ID = 450 * defect; IG = 900 * (1 - 0.2 * defect)
    pos_G = 1582 + 6 * defect; w_D = 40 + 30 * defect; w_G = 15 + 8 * defect
    spec = np.empty((ny * nx, nw), dtype=np.float32)
    for i in range(ny):
        for j in range(nx):
            s = (pseudo_voigt(x, ID[i, j], 1350, w_D[i, j], 0.7)
               + pseudo_voigt(x, IG[i, j], pos_G[i, j], w_G[i, j], 0.9)
               + pseudo_voigt(x, 0.3 * ID[i, j], 1620, 20, 0.85))
            bg = 300 + 200 * YY[i, j] + 0.05 * (x - 1000) + 70 * np.exp(-(x - 1050) / 200)
            spec[i * nx + j] = s + bg + rng.normal(0, 3.5, size=nw)
    return x, spec

sizes = [(20, 20), (45, 45), (71, 71), (100, 100), (142, 142)]  # up to ~20k
nw = 500
results = []
print("Running scalability benchmark (may take a few minutes)...")
for ny, nx in sizes:
    N = nx * ny
    print(f"  -> {N} spectra")
    x, X = make_map(nx, ny, nw, seed=13)

    # 1) baseline
    t0 = time.time()
    Xc = np.empty_like(X)
    for k in range(N):
        Xc[k] = X[k] - arpls(X[k], lam=1e6, ratio=1e-3, n_iter=10)
    t_bg = time.time() - t0

    # 2) 3-peak fit with scipy curve_fit (faster than lmfit)
    p0 = [3000, 1350, 40, 9000, 1585, 18, 800, 1620, 15, 0.8]
    lb = [  0, 1330, 10,    0, 1570,  5,   0, 1610,  3, 0]
    ub = [1e6, 1370, 80,  1e6, 1605, 40, 1e6, 1640, 30, 1]
    t0 = time.time()
    for k in range(N):
        try:
            curve_fit(pv_triple, x, Xc[k], p0=p0, bounds=(lb, ub), maxfev=200)
        except Exception:
            pass
    t_fit = time.time() - t0

    # 3) MVA
    t0 = time.time()
    PCA(n_components=5, random_state=0).fit(Xc)
    Xnn = Xc - Xc.min() + 1e-3
    NMF(n_components=3, init="nndsvda", random_state=0, max_iter=200).fit(Xnn)
    KMeans(n_clusters=3, n_init=5, random_state=0).fit(Xc)
    t_mva = time.time() - t0

    total = t_bg + t_fit + t_mva
    print(f"     bg {t_bg:.1f}s  fit {t_fit:.1f}s  mva {t_mva:.1f}s  total {total:.1f}s")
    results.append(dict(N=N, t_bg=t_bg, t_fit=t_fit, t_mva=t_mva, t_total=total))

# plot
fig, ax = plt.subplots(figsize=(7, 4.5))
xs = [r["N"] for r in results]
ax.plot(xs, [r["t_bg"]   for r in results], "o-", label="arPLS baseline")
ax.plot(xs, [r["t_fit"]  for r in results], "s-", label="3-peak Pseudo-Voigt fit")
ax.plot(xs, [r["t_mva"]  for r in results], "^-", label="PCA+NMF+KMeans")
ax.plot(xs, [r["t_total"]for r in results], "k--", lw=2, label="total")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("number of spectra in map")
ax.set_ylabel("wall-clock time (s)")
ax.set_title("Scalability: full pipeline on a single CPU core")
ax.legend()
for r in results:
    ax.annotate(f"{r['t_total']:.0f}s", (r["N"], r["t_total"]),
                xytext=(5, 5), textcoords="offset points", fontsize=8)
fig.savefig(f"{FIG_DIR}/fig5_scalability.png")
plt.close(fig)
with open(f"{FIG_DIR}/benchmarks.json", "w") as f:
    json.dump(results, f, indent=2)
print("fig5 done")


# ----------------- FIG 6 — SWCNT ----------------------------------------
x5 = np.linspace(100, 1700, 1600)
y5 = (pseudo_voigt(x5, 180, 175, 8, 0.6)
    + pseudo_voigt(x5, 220, 214, 7, 0.6)
    + pseudo_voigt(x5, 650, 1560, 55, 0.3)   # G- broad metallic
    + pseudo_voigt(x5, 920, 1592, 14, 0.9)   # G+
    + pseudo_voigt(x5, 110, 1345, 45, 0.7))  # weak D
bg = 60 + 0.03 * (x5 - 100) + 30 * np.exp(-(x5 - 100) / 500)
y5 = y5 + bg + np.random.normal(0, 3, size=x5.size)

# export to CSV too
np.savetxt("/sessions/blissful-nice-dijkstra/paper/datasets/05_swcnt_rbm_G.csv",
           np.column_stack([x5, y5]),
           header="raman_shift_cm-1,intensity", delimiter=",", comments="")

yc = y5 - arpls(y5, lam=1e6, ratio=1e-3, n_iter=15)
m1 = (x5 > 140) & (x5 < 260)
m2 = (x5 > 1500) & (x5 < 1650)
mR1 = PseudoVoigtModel(prefix="R1_"); mR1.set_param_hint("R1_center", value=175, min=160, max=190); mR1.set_param_hint("R1_sigma",value=4,min=1,max=10)
mR2 = PseudoVoigtModel(prefix="R2_"); mR2.set_param_hint("R2_center", value=215, min=200, max=230); mR2.set_param_hint("R2_sigma",value=4,min=1,max=10)
modR = mR1 + mR2
pars = modR.make_params(R1_amplitude=1000, R2_amplitude=1000)
fitR = modR.fit(yc[m1], pars, x=x5[m1])

mGm = PseudoVoigtModel(prefix="Gm_")
mGm.set_param_hint("Gm_center", value=1560, min=1540, max=1580)
mGm.set_param_hint("Gm_sigma", value=25, min=10, max=60)
mGp = PseudoVoigtModel(prefix="Gp_")
mGp.set_param_hint("Gp_center", value=1592, min=1580, max=1605)
mGp.set_param_hint("Gp_sigma", value=8, min=3, max=20)
modG = mGm + mGp
pars = modG.make_params(Gm_amplitude=4000, Gp_amplitude=6000)
fitG = modG.fit(yc[m2], pars, x=x5[m2])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
axes[0].plot(x5[m1], yc[m1], color="0.2", lw=0.8, label="data")
axes[0].plot(x5[m1], fitR.best_fit, color="crimson", lw=1.3, label="fit")
comps = fitR.eval_components(x=x5[m1])
for k, c in zip(comps, ["#1f77b4", "#ff7f0e"]):
    axes[0].fill_between(x5[m1], comps[k], alpha=0.3, color=c, label=k.rstrip("_"))
d1 = 224 / fitR.params["R1_center"].value
d2 = 224 / fitR.params["R2_center"].value
axes[0].set_xlabel(r"Raman shift (cm$^{-1}$)"); axes[0].set_ylabel("Intensity")
axes[0].set_title(f"a) SWCNT RBM — d$_1$ = {d1:.2f} nm,  d$_2$ = {d2:.2f} nm")
axes[0].legend()

axes[1].plot(x5[m2], yc[m2], color="0.2", lw=0.8, label="data")
axes[1].plot(x5[m2], fitG.best_fit, color="crimson", lw=1.3, label="fit")
compsG = fitG.eval_components(x=x5[m2])
for k, c in zip(compsG, ["#2ca02c", "#9467bd"]):
    axes[1].fill_between(x5[m2], compsG[k], alpha=0.3, color=c, label=k.rstrip("_"))
dG = fitG.params["Gp_center"].value - fitG.params["Gm_center"].value
axes[1].set_xlabel(r"Raman shift (cm$^{-1}$)"); axes[1].set_ylabel("Intensity")
axes[1].set_title(f"b) SWCNT G-band splitting  ΔG = {dG:.1f} cm$^{{-1}}$")
axes[1].legend()
fig.tight_layout()
fig.savefig(f"{FIG_DIR}/fig6_swcnt.png")
plt.close(fig)
print("fig6 done")
print("results:", results)
