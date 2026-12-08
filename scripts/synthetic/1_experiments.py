"""
Synthetic sine-wave experiments (E1-E5).  Results are stored in results/raw.pkl;
LaTeX tables and figures are produced from it by 3_tables.py and 4_figures.py.

E1  four ways to choose the hyper-parameters, all kernels
E2  error vs. distance to the nearest context point
E3  hyper-parameter surfaces (test MSE) for the SE kernel
E4  number of context points
E5  noise level
"""
import pickle
import time

import numpy as np

from gpthesis import gp, paths

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

N_TRAIN, N_TEST = 300, 500          # meta-training / test tasks (n_context=5, n_test=50)
KEYS = list(gp.KERNELS)
R = {}

# --------------------------------------------------------------------------- #
# E1  Four ways to choose the hyperparameters, all kernels (c = 0.1)
# --------------------------------------------------------------------------- #
train = gp.make_tasks(1, N_TRAIN)
test = gp.make_tasks(2, N_TEST)
R["floor_mse_y"] = float(np.mean(test["sigma"] ** 2))          # irreducible error E[sigma^2]
R["EA2"] = float(np.mean(test["A"] ** 2))

main = {}
for key in KEYS:
    k = gp.KERNELS[key]
    e = {}
    e["default"] = dict(theta=gp.full_default(k),
                        metrics=gp.evaluate_shared(test, k, k.x0, gp.SN_X0))
    th, _ = gp.fit_shared(k, train, "lml", n_starts=6, seed=0)
    e["shared_lml"] = dict(theta=th, metrics=gp.evaluate_shared(test, k, th[:-1], th[-1]))
    th, _ = gp.fit_shared(k, train, "mse", n_starts=6, seed=0)
    e["shared_mse"] = dict(theta=th, metrics=gp.evaluate_shared(test, k, th[:-1], th[-1]))
    log(f"{key}: shared fits done  (LML-tuned MSE={e['shared_lml']['metrics']['mse_y'].mean():.4f}, "
        f"MSE-tuned MSE={e['shared_mse']['metrics']['mse_y'].mean():.4f})")
    thetas = np.array([gp.fit_per_task(k, test["Xc"][t], test["yc"][t], n_starts=4, seed=t)
                       for t in range(N_TEST)])
    e["per_task"] = dict(theta=thetas, metrics=gp.evaluate_per_task(test, k, thetas))
    log(f"{key}: per-task ML-II done (MSE={e['per_task']['metrics']['mse_y'].mean():.4f})")
    main[key] = e
R["main"] = main
R["train_seed"], R["test_seed"] = 1, 2

# --------------------------------------------------------------------------- #
# E2  Error vs. distance to nearest context point (MSE-tuned hyperparameters)
# --------------------------------------------------------------------------- #
edges = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 10.0])
dist = np.min(np.abs(test["Xt"][:, :, None] - test["Xc"][:, None, :]), axis=2)      # (T, m)
R["dist_edges"] = edges
R["dist_curves"] = {}
for key in KEYS:
    k = gp.KERNELS[key]
    th = main[key]["shared_mse"]["theta"]
    fm, fv, _ = gp.gp_predict_batch(test["Xc"], test["yc"], test["Xt"], k, th[:-1], th[-1])
    rel = (test["ft"] - fm) ** 2 / (0.5 * test["A"][:, None] ** 2)
    idx = np.digitize(dist, edges) - 1
    R["dist_curves"][key] = np.array([rel[idx == b].mean() for b in range(len(edges) - 1)])
R["dist_counts"] = np.array([(np.digitize(dist, edges) - 1 == b).sum() for b in range(len(edges) - 1)])
log("distance curves done")

# --------------------------------------------------------------------------- #
# E3  Hyper-parameter surfaces for SE (mean test MSE over the 500 test tasks)
# --------------------------------------------------------------------------- #
se = gp.KERNELS["SE"]
ths = main["SE"]["shared_lml"]["theta"]                     # [ell, sf, sn] from pooled marginal likelihood
ells = np.exp(np.linspace(np.log(0.15), np.log(12), 30))
sns = np.exp(np.linspace(np.log(0.005), np.log(1.5), 30))
sfs = np.exp(np.linspace(np.log(0.1), np.log(12), 30))
H1 = np.empty((len(ells), len(sns)))
H2 = np.empty((len(ells), len(sfs)))
for i, l in enumerate(ells):
    for j, s in enumerate(sns):
        fm, _, _ = gp.gp_predict_batch(test["Xc"], test["yc"], test["Xt"], se, [l, ths[1]], s)
        H1[i, j] = np.mean((test["yt"] - fm) ** 2)
    for j, s in enumerate(sfs):
        fm, _, _ = gp.gp_predict_batch(test["Xc"], test["yc"], test["Xt"], se, [l, s], ths[2])
        H2[i, j] = np.mean((test["yt"] - fm) ** 2)
R["heat"] = dict(ells=ells, sns=sns, sfs=sfs, H_ell_sn=H1, H_ell_sf=H2, theta_lml=ths,
                 theta_mse=main["SE"]["shared_mse"]["theta"])
log("heatmaps done")

# --------------------------------------------------------------------------- #
# E4  Number of context points (hyperparameters re-tuned for every n, MSE objective)
# --------------------------------------------------------------------------- #
ns = [2, 3, 4, 5, 7, 10, 15, 20]
R["ctx"] = dict(ns=ns, mse_y={}, mse_f={}, se_f={}, theta={})
for key in KEYS:
    R["ctx"]["mse_y"][key], R["ctx"]["mse_f"][key], R["ctx"]["se_f"][key], R["ctx"]["theta"][key] = [], [], [], []
for n in ns:
    tr = gp.make_tasks(100 + n, N_TRAIN, n_context=n)
    te = gp.make_tasks(200 + n, N_TEST, n_context=n)
    for key in KEYS:
        k = gp.KERNELS[key]
        th, _ = gp.fit_shared(k, tr, "mse", n_starts=4, seed=0)
        m = gp.evaluate_shared(te, k, th[:-1], th[-1])
        R["ctx"]["mse_y"][key].append(m["mse_y"].mean())
        R["ctx"]["mse_f"][key].append(m["mse_f"].mean())
        R["ctx"]["se_f"][key].append(m["mse_f"].std(ddof=1) / np.sqrt(N_TEST))
        R["ctx"]["theta"][key].append(th)
    log(f"context size n={n} done")

# --------------------------------------------------------------------------- #
# E5  Noise level sigma = c*A
# --------------------------------------------------------------------------- #
cs = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
nkeys = ["SE", "M52", "PER", "COS"]
R["noise"] = dict(cs=cs, keys=nkeys, res={}, floor=[], EA2=None)
for key in nkeys:
    R["noise"]["res"][key] = dict(mse_f_mse=[], mse_f_lml=[], mse_f_fixed=[], sn_lml=[], sn_mse=[], th_lml=[], th_mse=[])
theta_c01 = {key: main[key]["shared_mse"]["theta"] for key in nkeys}      # tuned at c=0.1
for i, c in enumerate(cs):
    tr = gp.make_tasks(300 + i, N_TRAIN, noise_ratio=c)
    te = gp.make_tasks(400 + i, N_TEST, noise_ratio=c)
    R["noise"]["floor"].append(float(np.mean(te["sigma"] ** 2)))
    R["noise"]["EA2"] = float(np.mean(te["A"] ** 2))
    for key in nkeys:
        k = gp.KERNELS[key]
        th_m, _ = gp.fit_shared(k, tr, "mse", n_starts=4, seed=0)
        th_l, _ = gp.fit_shared(k, tr, "lml", n_starts=4, seed=0)
        r = R["noise"]["res"][key]
        r["mse_f_mse"].append(gp.evaluate_shared(te, k, th_m[:-1], th_m[-1])["mse_f"].mean())
        r["mse_f_lml"].append(gp.evaluate_shared(te, k, th_l[:-1], th_l[-1])["mse_f"].mean())
        t0 = theta_c01[key]
        r["mse_f_fixed"].append(gp.evaluate_shared(te, k, t0[:-1], t0[-1])["mse_f"].mean())
        r["sn_lml"].append(th_l[-1])
        r["sn_mse"].append(th_m[-1])
        r["th_lml"].append(th_l)
        r["th_mse"].append(th_m)
    log(f"noise ratio c={c} done")

with open(paths.results("raw.pkl"), "wb") as fh:
    pickle.dump(R, fh)
log(f"saved {paths.results('raw.pkl')}")
