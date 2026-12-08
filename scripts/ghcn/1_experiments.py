"""
All experiments on GHCN-M v4 station temperatures (results -> results/real.pkl).

E_A  main comparison on raw monthly temperature: baselines, GP models, four ways to set the
     hyper-parameters (shared pooled ML, shared min-NLL, per-task ML-II, regional pooled ML)
E_B  number of context stations
E_D  temperature anomalies (w.r.t. the 1991-2020 station climatology)
E_E  homogenised (QCF) instead of unadjusted (QCU) data

Training tasks come from 1991-2005 and test tasks from 2006-2020.
"""
import pickle
import time
import warnings

import numpy as np

from gpthesis import ghcn_tasks as GT
from gpthesis import gp_spatial as GS
from gpthesis import paths

warnings.simplefilter("ignore")
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)


TRAIN_YEARS, TEST_YEARS = range(1991, 2006), range(2006, 2021)
N_CTX, N_TEST = 10, 20
R = {}

# ------------------------------------------------------------------ data and QC statistics
cube, inv, qcu_stats = GT.build_cube("qcu")
cubef, _, qcf_stats = GT.build_cube("qcf")
clim = GT.climatology(cube)
R["qcu_stats"], R["qcf_stats"] = qcu_stats, qcf_stats

both = np.isfinite(cube) & np.isfinite(cubef)
diff = (cubef - cube)[both]                  # effect of homogenisation on values present in both
R["adjust_stats"] = dict(n_both=int(both.sum()),
                         mean_abs=float(np.abs(diff).mean()),
                         frac_changed=float((np.abs(diff) > 0.005).mean()),
                         frac_gt05=float((np.abs(diff) > 0.5).mean()),
                         mean=float(diff.mean()))
R["n_stations_used"] = int(np.isfinite(cube).any(axis=(1, 2)).sum())
R["stations_per_month"] = np.isfinite(cube).sum(0).reshape(-1)          # (30*12,)
R["inv"] = dict(lat=inv["lat"], lon=inv["lon"], elev=inv["elev"], ids=inv["ids"])
log(f"data ready; QC-removed {qcu_stats['n_flagged']} of {qcu_stats['n_present']} qcu values in 1991-2020")


def lab(c):
    """Continental label of station c."""
    return GT.region_label(inv["lat"][c], inv["lon"][c])


def group(c):
    """Coarser grouping used for regional hyper-parameters."""
    label = lab(c)
    return label if label in ("North America", "Europe", "Asia") else "Rest"


def pack(e):
    """Keep only the per-task metrics that later scripts need."""
    out = {k: e[k] for k in ("mse", "nll", "cover", "err", "std") if k in e}
    if "lml" in e:
        out["lml"] = e["lml"]
    return out


# ------------------------------------------------------------------ E_A: main comparison (raw temperature)
samp = GT.Sampler(cube, inv)
tr = samp.make_tasks(11, 600, TRAIN_YEARS, N_CTX, N_TEST)
# NOTE: the original script passed `TRAIN_YEARS and TEST_YEARS` here.  In Python `a and b`
# returns b when a is non-empty, so that expression was exactly TEST_YEARS (same result).
te = samp.make_tasks(12, 1000, TEST_YEARS, N_CTX, N_TEST)
Xtc, ytc, Xts, yts = GT.split(tr)
Xc, yc, Xs, ys = GT.split(te)
for tasks in (te, tr):
    tasks["region"] = np.array([lab(c) for c in tasks["center"]])
    tasks["group"] = np.array([group(c) for c in tasks["center"]])
    tasks["clat"], tasks["clon"] = inv["lat"][tasks["center"]], inv["lon"][tasks["center"]]
R["train_tasks"], R["test_tasks"] = tr, te

res = {"baseline": {}, "shared_lml": {}, "shared_nll": {}, "per_task": {}, "regional_lml": {}}
res["baseline"]["Constant"] = pack(GS.baseline_constant(yc, ys))
res["baseline"]["IDW"] = pack(GS.baseline_idw(Xc, yc, Xs, ys))
res["baseline"]["OLS (elev.)"] = pack(GS.baseline_ols(Xc, yc, Xs, ys, "elev"))
res["baseline"]["OLS (lat, lon, elev.)"] = pack(GS.baseline_ols(Xc, yc, Xs, ys, "full"))
theta = {"shared_lml": {}, "shared_nll": {}, "per_task": {}, "regional_lml": {}}
MAIN = ["LIN", "SE0", "SE", "M12", "M32", "M52", "RQ", "SEARD"]

# shared hyper-parameters, fitted on the training tasks with two objectives
for key in MAIN:
    m = GS.MODELS[key]
    for obj in ("lml", "nll"):
        th = GS.fit_shared(m, Xtc, ytc, Xts, yts, obj, n_starts=4, seed=0)
        theta[f"shared_{obj}"][key] = th
        res[f"shared_{obj}"][key] = pack(GS.evaluate_shared(m, th, Xc, yc, Xs, ys))
    log(f"{key}: shared fits done  "
        f"MSE(lml)={res['shared_lml'][key]['mse'].mean():.3f}  "
        f"NLL(lml)={res['shared_lml'][key]['nll'].mean():.3f}  "
        f"NLL(nll)={res['shared_nll'][key]['nll'].mean():.3f}")

# per-task type-II maximum likelihood on the 10 context stations of every test task
for key in MAIN:
    m = GS.MODELS[key]
    ths = np.array([GS.fit_per_task(m, Xc[t], yc[t], n_starts=3, seed=t) for t in range(len(yc))])
    theta["per_task"][key] = ths
    res["per_task"][key] = pack(GS.evaluate_per_task(m, ths, Xc, yc, Xs, ys))
    log(f"{key}: per-task ML-II done  "
        f"MSE={res['per_task'][key]['mse'].mean():.3f}  NLL={res['per_task'][key]['nll'].mean():.3f}")

# regional hyper-parameters (pooled ML within each continental group)
groups = ["North America", "Europe", "Asia", "Rest"]
for key in ["SE", "M32"]:
    m = GS.MODELS[key]
    ths = {}
    out = {k: np.full(len(yc), np.nan) for k in ("mse", "nll", "cover")}
    err = np.zeros_like(ys)
    std = np.zeros_like(ys)
    for g in groups:
        it, ie = np.where(tr["group"] == g)[0], np.where(te["group"] == g)[0]
        th = GS.fit_shared(m, Xtc[it], ytc[it], Xts[it], yts[it], "lml", n_starts=3, seed=0)
        ths[g] = th
        e = GS.evaluate_shared(m, th, Xc[ie], yc[ie], Xs[ie], ys[ie])
        for k in out:
            out[k][ie] = e[k]
        err[ie], std[ie] = e["err"], e["std"]
    res["regional_lml"][key] = dict(**out, err=err, std=std)
    theta["regional_lml"][key] = ths
log("regional fits done")
R["main"], R["theta"] = res, theta

# ------------------------------------------------------------------ E_B: number of context stations
ns = [3, 5, 10, 20, 40]
CTX_MODELS = ["LIN", "SE", "M32"]
trB = samp.make_tasks(21, 400, TRAIN_YEARS, 40, N_TEST)
teB = samp.make_tasks(22, 600, TEST_YEARS, 40, N_TEST)
R["ctx"] = dict(ns=ns, n_tasks=len(teB["year"]), models={}, base={})
for key in CTX_MODELS:
    R["ctx"]["models"][key] = dict(mse=[], nll=[], theta=[], cover=[])
for n in ns:
    a = GT.split(trB, n)                    # (Xc, yc, Xs, ys) using the first n context stations
    b = GT.split(teB, n)
    for key in CTX_MODELS:
        m = GS.MODELS[key]
        th = GS.fit_shared(m, *a, "lml", n_starts=3, seed=0)
        e = GS.evaluate_shared(m, th, *b)
        for k in ("mse", "nll", "cover"):
            R["ctx"]["models"][key][k].append(e[k])
        R["ctx"]["models"][key]["theta"].append(th)
    bXc, byc, bXs, bys = b
    bl = {"Constant": GS.baseline_constant(byc, bys),
          "IDW": GS.baseline_idw(bXc, byc, bXs, bys),
          "OLS (elev.)": GS.baseline_ols(bXc, byc, bXs, bys, "elev")}
    if n >= 10:                             # the 4-parameter OLS needs enough stations
        bl["OLS (lat, lon, elev.)"] = GS.baseline_ols(bXc, byc, bXs, bys, "full")
    for k, v in bl.items():
        R["ctx"]["base"].setdefault(k, {})[n] = dict(mse=v["mse"], nll=v["nll"])
    log(f"context size n={n} done")

# ------------------------------------------------------------------ E_D: temperature anomalies (no elevation needed)
sampA = GT.Sampler(cube, inv, target="anom", clim=clim)
trA = sampA.make_tasks(11, 600, TRAIN_YEARS, N_CTX, N_TEST)
teA = sampA.make_tasks(12, 1000, TEST_YEARS, N_CTX, N_TEST)
a, b = GT.split(trA), GT.split(teA)
bXc, byc, bXs, bys = b
R["anom"] = {"baseline": {"Constant": pack(GS.baseline_constant(byc, bys)),
                          "IDW": pack(GS.baseline_idw(bXc, byc, bXs, bys))},
             "shared_lml": {}, "shared_nll": {}, "theta_lml": {}, "theta_nll": {}}
for key in ["SE0", "M12_0", "M32_0", "M52_0", "RQ_0"]:
    m = GS.MODELS[key]
    for obj in ("lml", "nll"):
        th = GS.fit_shared(m, *a, obj, n_starts=3, seed=0)
        R["anom"][f"shared_{obj}"][key] = pack(GS.evaluate_shared(m, th, *b))
        R["anom"][f"theta_{obj}"][key] = th
    log(f"anomaly {key} done  MSE={R['anom']['shared_lml'][key]['mse'].mean():.3f}")
R["anom"]["test_month"] = teA["month"]

# ------------------------------------------------------------------ E_E: adjusted data (QCF)
sampF = GT.Sampler(cubef, inv)
trF = sampF.make_tasks(11, 600, TRAIN_YEARS, N_CTX, N_TEST)
teF = sampF.make_tasks(12, 1000, TEST_YEARS, N_CTX, N_TEST)
a, b = GT.split(trF), GT.split(teF)
bXc, byc, bXs, bys = b
R["qcf"] = {"baseline": {"Constant": pack(GS.baseline_constant(byc, bys)),
                         "IDW": pack(GS.baseline_idw(bXc, byc, bXs, bys)),
                         "OLS (lat, lon, elev.)": pack(GS.baseline_ols(bXc, byc, bXs, bys, "full"))},
            "shared_lml": {}}
for key in ["LIN", "SE", "M32", "SEARD"]:
    m = GS.MODELS[key]
    th = GS.fit_shared(m, *a, "lml", n_starts=3, seed=0)
    R["qcf"]["shared_lml"][key] = pack(GS.evaluate_shared(m, th, *b))
log("QCF check done")

with open(paths.results("real.pkl"), "wb") as fh:
    pickle.dump(R, fh)
log(f"saved {paths.results('real.pkl')}")
