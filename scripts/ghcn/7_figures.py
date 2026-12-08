"""
Figures fig_r1-fig_r9 for the GHCN study (figures/*.pdf, *.png).
Needs results/real.pkl and results/real2.pkl; writes a few statistics to results/real_fig_stats.pkl.
"""
import pickle

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from scipy.stats import norm

from gpthesis import gp_spatial as GS
from gpthesis import paths
from gpthesis.plotting import FIG_WIDTH as W, use_style
from gpthesis.plotting import save as _save

use_style()

with open(paths.results("real.pkl"), "rb") as fh:
    R = pickle.load(fh)
with open(paths.results("real2.pkl"), "rb") as fh:
    R2 = pickle.load(fh)
main, te, tr, inv = R["main"], R["test_tasks"], R["train_tasks"], R["inv"]
MAIN = ["LIN", "SE0", "SE", "M12", "M32", "M52", "RQ", "SEARD"]
LBL = {k: GS.MODELS[k].label for k in GS.MODELS}
COL = {"LIN": "#8c564b", "SE0": "#999999", "SE": "#0072B2", "M12": "#D55E00", "M32": "#E69F00", "M52": "#009E73",
       "RQ": "#CC79A7", "SEARD": "#56B4E9"}
BASE = ["Constant", "IDW", "OLS (elev.)", "OLS (lat, lon, elev.)"]
BCOL = {"Constant": "#bbbbbb", "IDW": "#aaaaaa", "OLS (elev.)": "#999999", "OLS (lat, lon, elev.)": "#888888"}
Xc, yc = te["X"][:, :10], te["y"][:, :10]
Xs, ys = te["X"][:, 10:], te["y"][:, 10:]
N = len(yc)


def save(fig, name):
    _save(fig, name, png_dpi=110)


def se(x):
    """Standard error of the mean, ignoring NaNs."""
    x = x[np.isfinite(x)]
    return x.std(ddof=1) / np.sqrt(len(x))


# distance of every test station to the nearest context station (horizontal, km)
dh = np.sqrt((Xs[:, :, None, 0] - Xc[:, None, :, 0]) ** 2 + (Xs[:, :, None, 1] - Xc[:, None, :, 1]) ** 2)
dnear = dh.min(2)

# ------------------------------------------------------------------ R1: data
fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
ax = axs[0]
ax.scatter(inv["lon"], inv["lat"], s=0.6, c="0.75", lw=0, label="all stations in inventory")
used = np.unique(te["st"])
ax.scatter(inv["lon"][used], inv["lat"][used], s=1.2, c="#0072B2", lw=0, label="stations in test tasks")
ax.scatter(te["clon"], te["clat"], s=4, c="#D55E00", marker="+", lw=0.5, label="task centres")
ax.set_xlim(-180, 180)
ax.set_ylim(-60, 85)
ax.set_xlabel("longitude")
ax.set_ylabel("latitude")
ax.legend(markerscale=4, loc="lower left", fontsize=6.5)
ax = axs[1]
spm = R["stations_per_month"]
t_ = 1991 + np.arange(len(spm)) / 12.0
ax.plot(t_, spm / 1000.0, lw=0.8, color="k")
ax.axvspan(1991, 2006, color="#009E73", alpha=0.15, label="training tasks")
ax.axvspan(2006, 2021, color="#D55E00", alpha=0.12, label="test tasks")
ax.set_xlabel("year")
ax.set_ylabel("stations reporting per month ($10^3$)")
ax.legend(fontsize=6.5, loc="lower left")
fig.tight_layout()
save(fig, "fig_r1_data")

# ------------------------------------------------------------------ R2: an example task (median error of Matern 3/2)
e = main["shared_lml"]["M32"]
t = int(np.argsort(e["mse"])[len(e["mse"]) // 2])
mean_t = ys[t] - e["err"][t]
std_t = e["std"][t]
fig, axs = plt.subplots(2, 2, figsize=(W, 5.4))
ax = axs[0, 0]
vmin, vmax = te["y"][t].min(), te["y"][t].max()
sc = ax.scatter(Xc[t, :, 0], Xc[t, :, 1], c=yc[t], s=60, cmap="coolwarm", vmin=vmin, vmax=vmax, edgecolor="k", lw=1.2, label="context (10)", zorder=3)
ax.scatter(Xs[t, :, 0], Xs[t, :, 1], c=ys[t], s=45, marker="^", cmap="coolwarm", vmin=vmin, vmax=vmax, edgecolor="0.3", lw=0.5, label="test (20)")
plt.colorbar(sc, ax=ax, label="observed $T$ ($^\\circ$C)", pad=0.02)
ax.set_xlabel("east (km)")
ax.set_ylabel("north (km)")
ax.set_aspect("equal", adjustable="datalim")
ax.legend(fontsize=7, loc="best")
ax.set_title(f"{te['region'][t]}, month {te['month'][t]+1}/{te['year'][t]}", fontsize=8)
ax = axs[0, 1]
lo, hi = min(ys[t].min(), mean_t.min()) - 2, max(ys[t].max(), mean_t.max()) + 2
ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
ax.errorbar(ys[t], mean_t, yerr=1.96 * std_t, fmt="o", ms=3.5, color="#E69F00", ecolor="#E69F00", elinewidth=0.9, capsize=1.5)
ax.set_xlabel("observed $T$ ($^\\circ$C)")
ax.set_ylabel("predicted $T$ ($^\\circ$C)")
ax.set_title(f"test stations, 95% intervals (MSE $=${e['mse'][t]:.2f} $^\\circ$C$^2$)", fontsize=8)
ax = axs[1, 0]
ax.scatter(Xc[t, :, 2], yc[t], c="k", s=25, label="context")
ax.scatter(Xs[t, :, 2], ys[t], facecolors="none", edgecolors="#E69F00", s=28, label="test")
ax.set_xlabel("elevation (km)")
ax.set_ylabel("observed $T$ ($^\\circ$C)")
ax.legend(fontsize=7)
ax = axs[1, 1]
edges = np.array([0, 10, 20, 40, 80, 160, 320, 700])
idx = np.digitize(dnear.ravel(), edges) - 1
sd = e["std"].ravel()
q = np.array([np.percentile(sd[idx == b], [25, 50, 75]) for b in range(len(edges) - 1)])
cen = np.sqrt(np.maximum(edges[:-1], 5) * edges[1:])
ax.fill_between(cen, q[:, 0], q[:, 2], color="#E69F00", alpha=0.3, label="inter-quartile range")
ax.plot(cen, q[:, 1], "o-", color="#E69F00", ms=3.5, label="median")
ax.set_xscale("log")
ax.set_xlabel("distance to nearest context station (km)")
ax.set_ylabel("predictive std ($^\\circ$C)")
ax.legend(fontsize=7)
fig.tight_layout()
save(fig, "fig_r2_example")

# ------------------------------------------------------------------ R3: model comparison
rows = [(b, main["baseline"][b], BCOL[b]) for b in BASE] + [(LBL[k], main["shared_lml"][k], COL[k]) for k in MAIN]
fig, axs = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True)
ypos = np.arange(len(rows))[::-1]
for ax, met, xl in [(axs[0], "mse", "mean test MSE ($^\\circ$C$^2$)"), (axs[1], "nll", "mean test NLL (nats)")]:
    for y_, (name, r, c) in zip(ypos, rows):
        v = r[met]
        if np.all(np.isnan(v)):
            continue
        ax.barh(y_, np.nanmean(v), xerr=se(v), color=c, height=0.7, error_kw=dict(lw=0.8, capsize=1.5))
    ax.set_xlabel(xl)
    ax.grid(axis="y", visible=False)
axs[0].set_yticks(ypos)
axs[0].set_yticklabels([r[0] for r in rows])
axs[1].set_xlim(1.4, 2.4)
axs[0].set_xlim(0, 7)
fig.tight_layout()
save(fig, "fig_r3_models")

# ------------------------------------------------------------------ R4: calibration
levels = np.linspace(0.05, 0.99, 40)
curves = [("Mat\u00e9rn 3/2 + elev., shared ML", main["shared_lml"]["M32"], "#E69F00", "-"),
          ("Mat\u00e9rn 3/2 + elev., shared ML + adaptive amplitude", R2["M32"], "#000000", "-"),
          ("Mat\u00e9rn 3/2 + elev., shared NLL", main["shared_nll"]["M32"], "#D55E00", "--"),
          ("Mat\u00e9rn 3/2 + elev., per-task ML-II", main["per_task"]["M32"], "#CC79A7", "-"),
          ("OLS (lat, lon, elev.)", main["baseline"]["OLS (lat, lon, elev.)"], "#888888", "--"),
          ("Constant", main["baseline"]["Constant"], "#bbbbbb", "--")]
fig, axs = plt.subplots(1, 2, figsize=(W, 3.0))
ax = axs[0]
ax.plot([0, 1], [0, 1], "k:", lw=0.8)
for name, r, c, ls in curves:
    z = (r["err"] / r["std"]).ravel()
    cov = [np.mean(np.abs(z) <= norm.ppf(0.5 + p / 2)) for p in levels]
    ax.plot(levels, cov, ls, color=c, lw=(2.6 if name.endswith("shared ML") else 1.3), label=name)
ax.set_xlabel("nominal central-interval probability")
ax.set_ylabel("empirical coverage")
ax.legend(fontsize=5.6, loc="upper left")
ax = axs[1]
z = (main["shared_lml"]["M32"]["err"] / main["shared_lml"]["M32"]["std"]).ravel()
bins = np.linspace(-6, 6, 49)
ax.hist(np.clip(z, -6, 6), bins=bins, density=True, color="#E69F00", alpha=0.75, label="Mat\u00e9rn 3/2 + elev., shared ML")
xx = np.linspace(-6, 6, 300)
zs = (R2["M32"]["err"] / R2["M32"]["std"]).ravel()
ax.hist(np.clip(zs, -6, 6), bins=bins, density=True, histtype="step", color="k", lw=1.2, label="+ adaptive amplitude")
ax.plot(xx, norm.pdf(xx), "r-", lw=1, label="$\\mathcal{N}(0,1)$")
ax.set_yscale("log")
ax.set_ylim(1e-4, 1)
ax.set_xlabel("standardised error $(y_*-\\bar f_*)/\\sqrt{\\mathbb{V}[f_*]+\\sigma_n^2}$")
ax.set_ylabel("density")
ax.legend(fontsize=6.5, loc="lower center")
fig.tight_layout()
save(fig, "fig_r4_calibration")
R["_z_stats"] = dict(gt3=float(np.mean(np.abs(z) > 3)), gt2=float(np.mean(np.abs(z) > 2)), std=float(z.std()))
print("z stats", R["_z_stats"])

# ------------------------------------------------------------------ R5: hyper-parameter strategies
fig, axs = plt.subplots(1, 2, figsize=(W, 3.1))
bw = 0.26
for ax, met, yl in [(axs[0], "mse", "mean test MSE ($^\\circ$C$^2$)"), (axs[1], "nll", "mean test NLL (nats)")]:
    for i, (s, nm, c) in enumerate([("per_task", "per-task ML-II", "#E69F00"), ("shared_lml", "shared, pooled ML", "#0072B2"), ("shared_nll", "shared, min-NLL", "#009E73")]):
        vals = [main[s][k][met].mean() for k in MAIN]
        ers = [se(main[s][k][met]) for k in MAIN]
        ax.bar(np.arange(len(MAIN)) + (i - 1) * bw, vals, bw, yerr=ers, color=c, label=nm, capsize=1.2, error_kw=dict(lw=0.6))
    ax.set_xticks(range(len(MAIN)))
    ax.set_xticklabels([LBL[k].replace(" + elev.", "+E").replace("(no elevation)", "(no E)") for k in MAIN], rotation=40, ha="right", fontsize=7)
    ax.set_ylabel(yl)
    ax.grid(axis="x", visible=False)
axs[0].set_yscale("log")
axs[0].set_yticks([2, 3, 4])
axs[0].set_yticklabels(["2", "3", "4"])
axs[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axs[0].set_ylim(1.7, 5.5)
axs[1].set_ylim(1.5, None)
axs[0].legend(fontsize=6.5)
fig.tight_layout()
save(fig, "fig_r5_strategies")

# ------------------------------------------------------------------ R6: hyper-parameters
thp = R["theta"]["per_task"]["M32"]
thl = R["theta"]["shared_lml"]["M32"]
thn = R["theta"]["shared_nll"]["M32"]
names = GS.MODELS["M32"].names
fig, axs = plt.subplots(1, 3, figsize=(W, 2.6))
for ax, nm, xl in [(axs[0], "ell", "length scale $\\ell$ (km)"), (axs[1], "sf", "signal std $\\sigma_f$ ($^\\circ$C)"), (axs[2], "sn", "noise std $\\sigma_n$ ($^\\circ$C)")]:
    j = names.index(nm)
    lo, hi = GS.BOUNDS[nm][0], GS.BOUNDS[nm][1]
    ax.hist(np.log10(thp[:, j]), bins=np.linspace(np.log10(lo), np.log10(hi), 30), color="#CC79A7", alpha=0.8)
    ax.axvline(np.log10(thl[j]), color="#0072B2", lw=1.5, label="shared ML")
    ax.axvline(np.log10(thn[j]), color="#009E73", lw=1.5, ls="--", label="shared NLL")
    ax.set_xlabel(f"$\\log_{{10}}$ of {xl}")
axs[0].set_ylabel("number of tasks")
axs[0].legend(fontsize=6.5)
fig.tight_layout()
save(fig, "fig_r6_hyper")
# fraction of per-task fits that end (within 1%) on a box bound
frac_bound = {}
for nm in ("ell", "sf", "sn", "sb", "se"):
    v = thp[:, names.index(nm)]
    lo, hi = GS.BOUNDS[nm][0], GS.BOUNDS[nm][1]
    frac_bound[nm] = float(np.mean(v >= 0.99 * hi) + np.mean(v <= 1.01 * lo))
print("per-task M32 fraction at bounds:", frac_bound)

# ------------------------------------------------------------------ R7: number of context stations
C = R["ctx"]
C2 = R2["ctx_scaled"]
fig, axs = plt.subplots(1, 2, figsize=(W, 2.9))
for ax, met, yl in [(axs[0], "mse", "mean test MSE ($^\\circ$C$^2$)"), (axs[1], "nll", "mean test NLL (nats)")]:
    for key in ["LIN", "SE", "M32"]:
        ax.plot(C["ns"], [np.mean(v) for v in C["models"][key][met]], "o-", ms=3.5, color=COL[key], label=LBL[key])
    for b, ls in [("Constant", ":"), ("IDW", ":"), ("OLS (elev.)", "--"), ("OLS (lat, lon, elev.)", "--")]:
        if met == "nll" and b == "IDW":
            continue
        ns_ = [n for n in C["ns"] if n in C["base"][b]]
        ax.plot(ns_, [np.nanmean(C["base"][b][n][met]) for n in ns_], ls, marker="s", ms=3, color=BCOL[b], label=b)
    if met == "nll":
        ax.plot(C2["ns"], [np.mean(v) for v in C2["nll"]], "o-", ms=3.5, color="k", label="Mat\u00e9rn 3/2 + elev., adaptive amplitude")
    ax.set_xscale("log")
    ax.set_xticks(C["ns"])
    ax.set_xticklabels(C["ns"])
    ax.set_xlabel("number of context stations $n$")
    ax.set_ylabel(yl)
axs[0].set_yscale("log")
axs[1].set_ylim(1.15, 2.6)
axs[0].legend(fontsize=6.3, ncol=1)
axs[1].legend(fontsize=6, loc="upper right")
fig.tight_layout()
save(fig, "fig_r7_context")

# ------------------------------------------------------------------ R8: breakdown
curves = [("Constant", main["baseline"]["Constant"], "#bbbbbb"), (LBL["SE0"], main["shared_lml"]["SE0"], "#999999"),
          (LBL["M32"], main["shared_lml"]["M32"], "#E69F00")]
fig, axs = plt.subplots(2, 2, figsize=(W, 5.0))
ax = axs[0, 0]
for name, r, c in curves:
    ax.plot(np.arange(1, 13), [r["mse"][te["month"] == m].mean() for m in range(12)], "o-", ms=3, color=c, label=name)
ax.set_xlabel("month")
ax.set_ylabel("mean MSE ($^\\circ$C$^2$)")
ax.set_xticks(range(1, 13))
ax.legend(fontsize=6.5)
ax = axs[0, 1]
groups = ["North America", "Europe", "Asia", "Rest"]
ng = [np.sum(te["group"] == g) for g in groups]
for i, (name, r, c) in enumerate(curves):
    ax.bar(np.arange(4) + (i - 1) * 0.27, [r["mse"][te["group"] == g].mean() for g in groups], 0.27, color=c)
ax.set_xticks(range(4))
ax.set_xticklabels([f"{g}\n($n$={k})" for g, k in zip(["N. America", "Europe", "Asia", "Rest"], ng)], fontsize=7)
ax.set_ylabel("mean MSE ($^\\circ$C$^2$)")
ax.grid(axis="x", visible=False)
ax = axs[1, 0]
edges = np.array([0, 10, 20, 40, 80, 160, 320, 700])
idx = np.digitize(dnear, edges) - 1
cen = np.sqrt(np.maximum(edges[:-1], 5) * edges[1:])
for name, r, c in curves:
    sq = r["err"] ** 2
    ax.plot(cen, [sq[idx == b].mean() for b in range(len(cen))], "o-", ms=3, color=c, label=name)
ax.set_xscale("log")
ax.set_xlabel("distance to nearest context station (km)")
ax.set_ylabel("mean squared error ($^\\circ$C$^2$)")
ax = axs[1, 1]
eedges = np.array([-1, 0.2, 0.5, 1.0, 2.0, 6.0])
eidx = np.digitize(Xs[:, :, 2], eedges) - 1
for i, (name, r, c) in enumerate(curves):
    sq = r["err"] ** 2
    ax.bar(np.arange(5) + (i - 1) * 0.27, [sq[eidx == b].mean() for b in range(5)], 0.27, color=c)
ax.set_xticks(range(5))
ax.set_xticklabels(["<0.2", "0.2--0.5", "0.5--1", "1--2", ">2"])
ax.set_xlabel("elevation of test station (km)")
ax.set_ylabel("mean squared error ($^\\circ$C$^2$)")
ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "fig_r8_breakdown")

# ------------------------------------------------------------------ R9: task-adaptive amplitude
A = R2["M32"]
fig, axs = plt.subplots(1, 2, figsize=(W, 2.8))
ax = axs[0]
ax.hist(np.log10(A["s2"]), bins=30, color="#E69F00", alpha=0.8)
ax.axvline(0, color="k", ls="--", lw=1, label="$\\hat s^2=1$ (shared model)")
ax.set_xlabel("$\\log_{10}\\hat s^2$ (fitted variance scale per task)")
ax.set_ylabel("number of test tasks")
ax.legend(fontsize=7)
ax = axs[1]
q = np.array([np.percentile(A["s2"][te["month"] == m], [25, 50, 75]) for m in range(12)])
ax.fill_between(np.arange(1, 13), q[:, 0], q[:, 2], color="#E69F00", alpha=0.3, label="inter-quartile range")
ax.plot(np.arange(1, 13), q[:, 1], "o-", color="#E69F00", ms=3.5, label="median")
ax.axhline(1, color="k", ls="--", lw=1)
ax.set_xlabel("month")
ax.set_ylabel("$\\hat s^2$")
ax.set_xticks(range(1, 13))
ax.legend(fontsize=7)
fig.tight_layout()
save(fig, "fig_r9_adaptive")

with open(paths.results("real_fig_stats.pkl"), "wb") as fh:
    pickle.dump({"z": R["_z_stats"], "frac_bound": frac_bound, "example_task": int(t)}, fh)
