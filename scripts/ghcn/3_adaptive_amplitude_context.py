"""
Task-adaptive amplitude for different numbers of context stations.

Re-creates the tasks of the context-size study (E_B in 1_experiments.py, same seeds) and reuses
its fitted Matern 3/2 hyper-parameters.  Adds R2["ctx_scaled"] to results/real2.pkl.
"""
import pickle
import warnings

import numpy as np

from gpthesis import ghcn_tasks as GT
from gpthesis import gp_spatial as GS
from gpthesis import paths

warnings.simplefilter("ignore")

with open(paths.results("real.pkl"), "rb") as fh:
    R = pickle.load(fh)
with open(paths.results("real2.pkl"), "rb") as fh:
    R2 = pickle.load(fh)

cube, inv, _ = GT.build_cube("qcu")
samp = GT.Sampler(cube, inv)
trB = samp.make_tasks(21, 400, range(1991, 2006), 40, 20)      # same seeds as in 1_experiments.py
teB = samp.make_tasks(22, 600, range(2006, 2021), 40, 20)
NUS = [0, 1, 2, 4, 8, 16, 32, 64, 1e9]

C = R["ctx"]
out = dict(ns=C["ns"], nll=[], nu=[], cover=[])
m = GS.MODELS["M32"]
for i, n in enumerate(C["ns"]):
    th = C["models"]["M32"]["theta"][i]
    a, b = GT.split(trB, n), GT.split(teB, n)
    grid = [np.mean(GS.evaluate_scaled(m, th, *a, nu)["nll"]) for nu in NUS]
    nu = NUS[int(np.argmin(grid))]
    e = GS.evaluate_scaled(m, th, *b, nu)
    out["nll"].append(e["nll"])
    out["nu"].append(nu)
    out["cover"].append(e["cover"])

    msg = (f"n={n:2d} nu={nu:>5} NLL shared {np.mean(C['models']['M32']['nll'][i]):.3f} "
           f"-> adaptive {e['nll'].mean():.3f}  | OLS(elev) {np.mean(C['base']['OLS (elev.)'][n]['nll']):.3f}")
    if n >= 10:
        msg += f" OLS(full) {np.mean(C['base']['OLS (lat, lon, elev.)'][n]['nll']):.3f}"
    print(msg)

R2["ctx_scaled"] = out
with open(paths.results("real2.pkl"), "wb") as fh:
    pickle.dump(R2, fh)
