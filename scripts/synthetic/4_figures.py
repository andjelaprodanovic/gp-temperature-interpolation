"""Figures fig01-fig11 for the synthetic study (figures/*.pdf, *.png).  Needs results/raw.pkl."""
import pickle

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LogNorm

from gpthesis import gp, paths
from gpthesis.plotting import FIG_WIDTH as W, save, use_style

use_style()

with open(paths.results("raw.pkl"), "rb") as fh:
    R = pickle.load(fh)
KEYS = list(gp.KERNELS)
NAME = {"SE": "SE", "M12": "Matérn 1/2", "M32": "Matérn 3/2", "M52": "Matérn 5/2",
        "RQ": "Rational quadratic", "PER": "Periodic", "COS": "Cosine"}
COL = {"SE": "#0072B2", "M12": "#D55E00", "M32": "#E69F00", "M52": "#009E73",
       "RQ": "#CC79A7", "PER": "#56B4E9", "COS": "#222222"}
STRAT = ["default", "per_task", "shared_lml", "shared_mse"]
STRAT_NAME = {"default": "Default $(\\ell{=}1,\\sigma_f{=}1,\\sigma_n{=}0.1)$", "per_task": "Per-task ML-II",
              "shared_lml": "Shared, pooled marginal likelihood", "shared_mse": "Shared, minimum test-MSE"}
STRAT_COL = {"default": "#BBBBBB", "per_task": "#E69F00", "shared_lml": "#0072B2", "shared_mse": "#009E73"}

test = gp.make_tasks(R["test_seed"], 500)
xg = np.linspace(-5, 5, 400)
main = R["main"]


def theta_of(key, strat, t=None):
    """Fitted theta of a kernel / strategy (for per-task fits: the one of task t)."""
    th = main[key][strat]["theta"]
    return th[t] if strat == "per_task" else th


def fit_on_grid(t, key, th):
    """Posterior on the plotting grid xg for test task t."""
    k = gp.KERNELS[key]
    fm, fv, lml = gp.gp_predict(test["Xc"][t], test["yc"][t], k, th[:-1], th[-1], xg)
    return fm, fv, lml


def draw_task(ax, t, key, th, samples=0, rng=None, title=None, legend=False, ybands=True):
    """Posterior of kernel `key` with hyper-parameters th on test task t."""
    k = gp.KERNELS[key]
    X, y = test["Xc"][t], test["yc"][t]
    A, phi = test["A"][t], test["phi"][t]
    fm, fv, lml = fit_on_grid(t, key, th)
    sd, sdy = np.sqrt(fv), np.sqrt(fv + th[-1] ** 2)
    if ybands:
        ax.fill_between(xg, fm - 1.96 * sdy, fm + 1.96 * sdy, color=COL[key], alpha=0.10, lw=0, label="95% band for $y_*$")
    ax.fill_between(xg, fm - 1.96 * sd, fm + 1.96 * sd, color=COL[key], alpha=0.25, lw=0, label="95% band for $f_*$")
    if samples:
        C = gp.gp_posterior_cov(X, k, th[:-1], th[-1], xg)
        S = gp.sample_gaussian(fm, C, samples, rng)
        for i, s in enumerate(S):
            ax.plot(xg, s, color=COL[key], lw=0.5, alpha=0.5, label="posterior samples" if i == 0 else None)
    ax.plot(xg, gp.sine_f(xg, A, phi), "k--", lw=1.0, label="true $f$")
    ax.plot(xg, fm, color=COL[key], lw=1.6, label="posterior mean")
    ax.plot(test["Xt"][t], test["yt"][t], ".", color="0.55", ms=3, label="test points", zorder=3)
    ax.plot(X, y, "kx", ms=6, mew=1.5, label="context points", zorder=4)
    ax.set_xlim(-5, 5)
    if title:
        ax.set_title(title)
    return fm, lml


# task selection (by SE / pooled-ML error: quantiles of the mse_y distribution; not cherry-picked)
mse_se = main["SE"]["shared_lml"]["metrics"]["mse_y"]
order = np.argsort(mse_se)


def task_at(q):
    """Index of the test task at quantile q of the SE error distribution."""
    return int(order[int(q * (len(order) - 1))])


t_med = task_at(0.5)

# ----------------------------------------------------------------------------------------- #
# Fig 1: prior samples
# ----------------------------------------------------------------------------------------- #
rng = np.random.default_rng(0)
panels = [("SE", [0.5, 1.0], "SE, $\\ell=0.5$"), ("SE", [1.0, 1.0], "SE, $\\ell=1$"), ("SE", [2.0, 1.0], "SE, $\\ell=2$"),
          ("M12", [1.0, 1.0], "Matérn 1/2, $\\ell=1$"), ("M32", [1.0, 1.0], "Matérn 3/2, $\\ell=1$"),
          ("M52", [1.0, 1.0], "Matérn 5/2, $\\ell=1$"), ("RQ", [1.0, 1.0, 1.0], "RQ, $\\ell=1,\\alpha=1$"),
          ("PER", [1.0, 1.0, 2 * np.pi], "Periodic, $\\ell=1,\\ p=2\\pi$"), ("COS", [1.0], "Cosine")]
fig, axs = plt.subplots(3, 3, figsize=(W, 5.2), sharex=True, sharey=True)
for ax, (key, p, ttl) in zip(axs.ravel(), panels):
    k = gp.KERNELS[key]
    K = k(xg[:, None] - xg[None, :], p)
    S = gp.sample_gaussian(np.zeros_like(xg), K, 4, rng, jitter=1e-6)
    for s in S:
        ax.plot(xg, s, color=COL[key], lw=1.0)
    ax.set_title(ttl)
for ax in axs[-1]:
    ax.set_xlabel("$x$")
for ax in axs[:, 0]:
    ax.set_ylabel("$f(x)$")
axs[0, 0].set_ylim(-3.2, 3.2)
fig.tight_layout()
save(fig, "fig01_prior_samples")

# ----------------------------------------------------------------------------------------- #
# Fig 2: effect of hyper-parameters (SE) on one task
# ----------------------------------------------------------------------------------------- #
sf0 = R["main"]["SE"]["shared_lml"]["theta"][1]
rows = [[(0.3, sf0, 0.1), (1.1, sf0, 0.1), (5.0, sf0, 0.1)],
        [(1.1, sf0, 0.005), (1.1, sf0, 0.1), (1.1, sf0, 0.8)]]
fig, axs = plt.subplots(2, 3, figsize=(W, 4.0), sharex=True, sharey=True)
for r in range(2):
    for c in range(3):
        l, sf, sn = rows[r][c]
        th = np.array([l, sf, sn])
        ax = axs[r, c]
        fm, lml = draw_task(ax, t_med, "SE", th, ybands=False)
        ax.set_title(f"$\\ell={l:g},\\ \\sigma_n={sn:g}$\n$\\log p(\\mathbf{{y}}|X)={lml:.1f}$")
for ax in axs[-1]:
    ax.set_xlabel("$x$")
for ax in axs[:, 0]:
    ax.set_ylabel("$y$")
h, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l_, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "fig02_hyper_effects")

# ----------------------------------------------------------------------------------------- #
# Fig 3: main example, SE kernel with pooled-ML hyper-parameters
# ----------------------------------------------------------------------------------------- #
th = theta_of("SE", "shared_lml")
fig, ax = plt.subplots(figsize=(W, 3.1))
fm, lml = draw_task(ax, t_med, "SE", th, samples=5, rng=np.random.default_rng(1))
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
save(fig, "fig03_example_se")
print("median task", t_med, "A=%.2f phi=%.2f" % (test["A"][t_med], test["phi"][t_med]),
      "mse_y=%.4f" % mse_se[t_med])

# ----------------------------------------------------------------------------------------- #
# Fig 4: SE on six tasks (quantiles of the error distribution)
# ----------------------------------------------------------------------------------------- #
qs = [0.10, 0.30, 0.50, 0.70, 0.90, 0.99]
fig, axs = plt.subplots(2, 3, figsize=(W, 4.0), sharex=True)
for ax, q in zip(axs.ravel(), qs):
    t = task_at(q)
    draw_task(ax, t, "SE", th, ybands=False,
              title=f"{int(q*100)}th pct. of error, $A={test['A'][t]:.2f}$\nMSE$={mse_se[t]:.3f}$")
for ax in axs[-1]:
    ax.set_xlabel("$x$")
for ax in axs[:, 0]:
    ax.set_ylabel("$y$")
h, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l_, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "fig04_se_tasks")

# ----------------------------------------------------------------------------------------- #
# Fig 5: kernel gallery on the same task (pooled-ML hyper-parameters)
# ----------------------------------------------------------------------------------------- #
fig, axs = plt.subplots(2, 4, figsize=(W + 0.4, 3.9), sharex=True, sharey=True)
for ax, key in zip(axs.ravel(), KEYS):
    thk = theta_of(key, "shared_lml")
    fm, lml = draw_task(ax, t_med, key, thk, ybands=False)
    mse = np.mean((test["yt"][t_med] - np.interp(test["Xt"][t_med], xg, fm)) ** 2)
    ax.set_title(f"{NAME[key]}\nMSE$={mse:.3f}$")
axs[1, 3].axis("off")
h, l_ = axs[0, 0].get_legend_handles_labels()
axs[1, 3].legend(h, l_, loc="center", frameon=False)
for ax in axs[-1, :3]:
    ax.set_xlabel("$x$")
for ax in axs[:, 0]:
    ax.set_ylabel("$y$")
axs[0, 0].set_ylim(-2.6, 2.6)
fig.tight_layout()
save(fig, "fig05_kernel_gallery")

# ----------------------------------------------------------------------------------------- #
# Fig 6: strategies x kernels (bar chart, log scale)
# ----------------------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(W, 3.3))
bw = 0.2
for i, s in enumerate(STRAT):
    m = [main[k][s]["metrics"]["mse_y"].mean() for k in KEYS]
    se = [main[k][s]["metrics"]["mse_y"].std(ddof=1) / np.sqrt(500) for k in KEYS]
    ax.bar(np.arange(len(KEYS)) + (i - 1.5) * bw, m, bw, yerr=se, color=STRAT_COL[s], label=STRAT_NAME[s],
           capsize=1.5, error_kw=dict(lw=0.7))
ax.axhline(R["floor_mse_y"], color="k", ls=":", lw=1, label="noise floor $E[\\sigma^2]$")
ax.set_yscale("log")
ax.set_ylim(0.012, 0.6)
ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.4])
ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2", "0.4"])
ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks(range(len(KEYS)))
ax.set_xticklabels([NAME[k].replace("Rational quadratic", "RQ") for k in KEYS], rotation=20)
ax.set_ylabel("mean test MSE (vs. noisy $y$)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
save(fig, "fig06_strategies")

# ----------------------------------------------------------------------------------------- #
# Fig 7: SE heat maps
# ----------------------------------------------------------------------------------------- #
Hh = R["heat"]
fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, constrained_layout=True)
for ax, (H, xs, xl, fixed) in zip(axs, [(Hh["H_ell_sn"], Hh["sns"], "noise std $\\sigma_n$", f"$\\sigma_f={Hh['theta_lml'][1]:.2f}$"),
                                         (Hh["H_ell_sf"], Hh["sfs"], "signal std $\\sigma_f$", f"$\\sigma_n={Hh['theta_lml'][2]:.2f}$")]):
    pc = ax.pcolormesh(xs, Hh["ells"], H, norm=LogNorm(vmin=0.2, vmax=1.5), cmap="viridis_r", shading="nearest")
    cs = ax.contour(xs, Hh["ells"], H, levels=[0.25, 0.3, 0.4, 0.6, 1.0], colors="w", linewidths=0.6)
    ax.clabel(cs, fmt="%.2f", fontsize=6)
    i, j = np.unravel_index(np.argmin(H), H.shape)
    ax.plot(xs[j], Hh["ells"][i], "r*", ms=9, mec="w", mew=0.5, label=f"min ({H[i, j]:.3f})")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel(xl)
    ax.set_title(f"fixed {fixed}")
    ax.grid(False)
    ax.legend(loc="lower left", fontsize=7)
axs[0].set_ylabel("length scale $\\ell$")
fig.colorbar(pc, ax=axs, label="mean test MSE", pad=0.02)
save(fig, "fig07_heatmaps")
print("heat minima:", [(np.min(Hh['H_ell_sn']), np.min(Hh['H_ell_sf']))])

# ----------------------------------------------------------------------------------------- #
# Fig 8: log marginal likelihood landscape for two tasks (profile over sigma_f)
# ----------------------------------------------------------------------------------------- #
se = gp.KERNELS["SE"]
mse_pt = main["SE"]["per_task"]["metrics"]["mse_y"]
mse_sh = main["SE"]["shared_lml"]["metrics"]["mse_y"]
t_bad = int(np.argmax(mse_pt - mse_sh))
ells = np.exp(np.linspace(np.log(0.15), np.log(20), 60))
sns_ = np.exp(np.linspace(np.log(0.005), np.log(1.0), 60))
sfs_ = np.exp(np.linspace(np.log(0.1), np.log(20), 30))
fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True, constrained_layout=True)
for ax, t, ttl in zip(axs, [t_med, t_bad], ["median task", "worst task for per-task ML-II"]):
    L = np.empty((len(ells), len(sns_)))
    for i, l in enumerate(ells):
        for j, s in enumerate(sns_):
            L[i, j] = max(gp.lml_single(test["Xc"][t], test["yc"][t], se, np.array([l, sf, s])) for sf in sfs_)
    pc = ax.contourf(sns_, ells, L, levels=np.linspace(L.max() - 12, L.max(), 13), cmap="viridis", extend="min")
    i, j = np.unravel_index(np.argmax(L), L.shape)
    ax.plot(sns_[j], ells[i], "r*", ms=10, mec="w", mew=0.5, clip_on=False, label="profile-likelihood maximum")
    ths = R["main"]["SE"]["shared_lml"]["theta"]
    ax.plot(ths[2], ths[0], "wo", ms=6, mec="k", clip_on=False, label="shared (pooled) optimum")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("noise std $\\sigma_n$")
    ax.set_title(f"{ttl}, $A={test['A'][t]:.2f}$\nMSE: per-task {mse_pt[t]:.2f}, shared {mse_sh[t]:.2f}")
    ax.grid(False)
axs[0].set_ylabel("length scale $\\ell$")
axs[0].legend(loc="upper left", fontsize=6.5)
fig.colorbar(pc, ax=axs, label="profile log marginal likelihood", pad=0.02)
save(fig, "fig08_lml_landscape")
print("bad task", t_bad, "per-task theta", main["SE"]["per_task"]["theta"][t_bad])

# ----------------------------------------------------------------------------------------- #
# Fig 9: number of context points
# ----------------------------------------------------------------------------------------- #
C = R["ctx"]
fig, ax = plt.subplots(figsize=(W, 3.3))
for key in KEYS:
    ax.errorbar(C["ns"], C["mse_f"][key], yerr=C["se_f"][key], marker="o", ms=3.5, lw=1.2, capsize=1.5,
                color=COL[key], label=NAME[key], ls="--" if key in ("PER", "COS") else "-")
ax.set_yscale("log")
ax.set_xlabel("number of context points $n$")
ax.set_ylabel("mean test MSE w.r.t. noise-free $f$")
ax.legend(ncol=2, fontsize=7.5)
save(fig, "fig09_context_size")

# ----------------------------------------------------------------------------------------- #
# Fig 10: noise level
# ----------------------------------------------------------------------------------------- #
N = R["noise"]
fig, axs = plt.subplots(1, 2, figsize=(W, 3.0))
ax = axs[0]
for key in N["keys"]:
    r = N["res"][key]
    ax.plot(N["cs"], r["mse_f_mse"], "o-", ms=3.5, color=COL[key], label=NAME[key] + " (re-tuned)")
    ax.plot(N["cs"], r["mse_f_fixed"], "s:", ms=3, color=COL[key], alpha=0.8, label=NAME[key] + " (tuned at $c{=}0.1$)")
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xlabel("noise ratio $c$ ($\\sigma=cA$)")
ax.set_ylabel("mean test MSE w.r.t. noise-free $f$")
ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
ax = axs[1]
cs_ = np.array(N["cs"])
ax.plot(cs_, np.sqrt(2) * cs_, "k-", lw=1, label="true noise/signal ratio $\\sqrt{2}\\,c$")


def ratio(key, which):
    """Fitted sigma_n / sigma_f for every noise level."""
    th_ = np.array(N["res"][key][which])
    return th_[:, -1] / th_[:, list(gp.KERNELS[key].names).index("sf")]


ax.plot(cs_, ratio("SE", "th_lml"), "o", color=COL["SE"], label="SE, pooled ML")
ax.plot(cs_, ratio("COS", "th_lml"), "^", color=COL["COS"], label="Cosine, pooled ML")
ax.plot(cs_, ratio("SE", "th_mse"), "x", color=COL["SE"], label="SE, min-MSE")
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xlabel("noise ratio $c$")
ax.set_ylabel("fitted $\\sigma_n/\\sigma_f$")
ax.legend(fontsize=7)
fig.tight_layout()
save(fig, "fig10_noise")

# ----------------------------------------------------------------------------------------- #
# Fig 11: error vs. distance to nearest context point
# ----------------------------------------------------------------------------------------- #
e = R["dist_edges"]
centers = np.arange(len(e) - 1)
fig, ax = plt.subplots(figsize=(W, 3.1))
for key in KEYS:
    ax.plot(centers, R["dist_curves"][key], marker="o", ms=3.5, color=COL[key], label=NAME[key],
            ls="--" if key in ("PER", "COS") else "-")
ax.set_yscale("log")
ax.set_xticks(centers)
ax.set_xticklabels([f"{e[i]:g}–{e[i+1]:g}" if e[i + 1] < 10 else f">{e[i]:g}" for i in centers])
ax.set_xlabel("distance to nearest context point")
ax.set_ylabel("relative squared error  $(f-\\bar f_*)^2/(A^2/2)$")
ax.legend(ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
save(fig, "fig11_error_distance")
print("bin counts", R["dist_counts"])
